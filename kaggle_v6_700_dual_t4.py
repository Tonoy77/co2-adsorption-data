"""Run the recorded two-worker screening partition."""
import os
import time
import zipfile
import urllib.request

import pandas as pd
import torch
import torch.multiprocessing as mp

from screening_inputs import INPUT_DIR, load_reference_energies, read_input
from screen_v6_stage1_mh1_worker import (
    condition_v6_slab, evaluate_v6_system, get_size_sorted_slab_keys, load_mh1_suite,
)
from v6_core_library import build_v6_modifiers, build_v6_slabs

partition = read_input("screening_partitions.csv")
KAGGLE_GPU0_SLAB_INDICES = [int(row["slab_index"]) for row in partition if row["worker"] == "gpu0"]
KAGGLE_GPU1_SLAB_INDICES = [int(row["slab_index"]) for row in partition if row["worker"] == "gpu1"]

def download_mace_mh1_checkpoint(dest_path):
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 50_000_000:
        print(f"[Model] Found cached MACE-MH-1 checkpoint: {dest_path} ({os.path.getsize(dest_path)/1e6:.1f} MB)", flush=True)
        return dest_path
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    urls = [
        "https://huggingface.co/mace-foundations/mace-mh-1/resolve/main/mace-mh-1.model",
        "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model",
    ]
    for u in urls:
        try:
            print(f"[Model] Downloading MACE-MH-1 from {u} ...", flush=True)
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            tmp = dest_path + ".tmp"
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(4 * 1024 * 1024)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(tmp) > 50_000_000:
                os.replace(tmp, dest_path)
                print(f"[Model] Downloaded MACE-MH-1 ({os.path.getsize(dest_path)/1e6:.1f} MB)", flush=True)
                return dest_path
        except Exception as exc:
            print(f"[Model] Mirror warning: {exc}", flush=True)
    raise RuntimeError("Could not download mace-mh-1.model from mirrors!")


def refresh_kaggle_zip(work_dir):
    zip_tmp = os.path.join(work_dir, "v6_kaggle_700_out.zip.tmp")
    zip_fin = os.path.join(work_dir, "v6_kaggle_700_out.zip")
    csvs = [f for f in ("results_v6_gpu0.csv", "results_v6_gpu1.csv", "results_v6_kaggle_700.csv",
                        "slabs_v6_gpu0.csv", "slabs_v6_gpu1.csv") if os.path.isfile(os.path.join(work_dir, f))]
    parts = [pd.read_csv(os.path.join(work_dir, f)) for f in ("results_v6_gpu0.csv", "results_v6_gpu1.csv")
             if os.path.isfile(os.path.join(work_dir, f))]
    if parts:
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["System_ID"], keep="last")
        merged.to_csv(os.path.join(work_dir, "results_v6_kaggle_700.csv"), index=False)
        if "results_v6_kaggle_700.csv" not in csvs:
            csvs.append("results_v6_kaggle_700.csv")

    with zipfile.ZipFile(zip_tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for cf in csvs:
            zf.write(os.path.join(work_dir, cf), cf)
        p_root = os.path.join(work_dir, "poscars_v6")
        if os.path.isdir(p_root):
            for root, _, files in os.walk(p_root):
                for fn in files:
                    full_p = os.path.join(root, fn)
                    zf.write(full_p, os.path.relpath(full_p, work_dir))
    os.replace(zip_tmp, zip_fin)


def run_kaggle_gpu_worker(gpu_id, slab_indices, work_dir, model_path):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    wid = f"gpu{gpu_id}"
    poscar_root = os.path.join(work_dir, "poscars_v6")
    slab_poscar_dir = os.path.join(poscar_root, "conditioned_slabs")
    os.makedirs(slab_poscar_dir, exist_ok=True)

    out_csv = os.path.join(work_dir, f"results_v6_{wid}.csv")
    slab_csv = os.path.join(work_dir, f"slabs_v6_{wid}.csv")

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] [{wid.upper()} @ {device}] {msg}", flush=True)

    slabs_all = build_v6_slabs()
    mods_all = build_v6_modifiers()
    refs = load_reference_energies(INPUT_DIR / "mace_reference_energies.csv")
    ordered_slabs = get_size_sorted_slab_keys(slabs_all)
    my_slabs = [ordered_slabs[i] for i in slab_indices]
    mod_keys = ["F01_Bare"] + [k for k in mods_all.keys() if k != "F01_Bare"]
    total_assigned = len(my_slabs) * len(mod_keys)

    suite = load_mh1_suite(model_path, device=device)
    log(f"Loaded MACE-MH-1 on {device} in {suite['load_s']}s | Assigned {len(my_slabs)} supports ({total_assigned} systems): {my_slabs}")

    done_ids = set()
    if os.path.isfile(out_csv):
        try:
            done_ids.update(pd.read_csv(out_csv)["System_ID"].dropna().tolist())
            log(f"Resuming: {len(done_ids)} systems already done in {out_csv}")
        except Exception:
            pass

    bare_cache = {}
    cnt = 0
    for s_key in my_slabs:
        rem = [mk for mk in mod_keys if f"{s_key}__{mk}" not in done_ids]
        if not rem:
            cnt += len(mod_keys)
            continue

        slab_entry = condition_v6_slab(s_key, slabs_all[s_key], suite, slab_poscar_dir, slab_csv, log)
        if f"{s_key}__F01_Bare" in done_ids and s_key not in bare_cache:
            _ = evaluate_v6_system(
                f"{s_key}__F01_Bare", s_key, "F01_Bare", slab_entry, mods_all["F01_Bare"], refs, suite, bare_cache, poscar_root
            )

        for m_key in mod_keys:
            sys_id = f"{s_key}__{m_key}"
            cnt += 1
            if sys_id in done_ids:
                continue
            try:
                row = evaluate_v6_system(
                    sys_id, s_key, m_key, slab_entry, mods_all[m_key], refs, suite, bare_cache, poscar_root
                )
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
                done_ids.add(sys_id)
                if cnt % 5 == 0 or m_key == "F01_Bare" or "Class3_Covalent" in str(row["Rxn_Class_Win"]):
                    log(
                        f"[{cnt}/{total_assigned}] {sys_id} ({row['Wall_Time_s']}s) | {row['Win_CO2_Channel']} ({row['Rxn_Class_Win']}) | "
                        f"CO2={row['dE_CO2_MH1_r2scan_kJ']} | H2O={row['dE_H2O_MH1_r2scan_kJ']} | Fold={row['Fold_Host_kJ']}"
                    )
            except Exception as exc:
                log(f"[ERROR] {sys_id} failed: {exc}")

        if gpu_id == 0:
            try:
                refresh_kaggle_zip(work_dir)
                log(f"Updated checkpoint archive v6_kaggle_700_out.zip after completing {s_key}!")
            except Exception as zexc:
                log(f"Zip note: {zexc}")

    log(f"FINISHED ALL {total_assigned} SYSTEMS ON {wid.upper()}!")


def main_kaggle():
    work_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("./kaggle_v6_out")
    os.makedirs(work_dir, exist_ok=True)
    model_path = download_mace_mh1_checkpoint(os.path.join(work_dir, "models", "mace-mh-1.model"))

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Detected {n_gpus} CUDA GPU(s). Work directory: {work_dir}", flush=True)

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=run_kaggle_gpu_worker, args=(0, KAGGLE_GPU0_SLAB_INDICES, work_dir, model_path))
        p1 = ctx.Process(target=run_kaggle_gpu_worker, args=(1, KAGGLE_GPU1_SLAB_INDICES, work_dir, model_path))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        run_kaggle_gpu_worker(0, KAGGLE_GPU0_SLAB_INDICES + KAGGLE_GPU1_SLAB_INDICES, work_dir, model_path)

    refresh_kaggle_zip(work_dir)
    merged_p = os.path.join(work_dir, "results_v6_kaggle_700.csv")
    n_done = len(pd.read_csv(merged_p)) if os.path.isfile(merged_p) else 0
    print("=" * 85, flush=True)
    print(f"ALL {n_done} / 700 KAGGLE SYSTEMS COMPLETE!", flush=True)
    print(f"Download archive: {os.path.join(work_dir, 'v6_kaggle_700_out.zip')}", flush=True)
    print("=" * 85, flush=True)


if __name__ == "__main__":
    main_kaggle()
