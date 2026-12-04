"""Recompute final courtyard comparisons against a single fixed full scan.

Uses cached feature handoffs and COLMAP models. Reconstructs each unique
condition once and saves every reconstruction for future metric-only rescoring.
No feature extraction or COLMAP model fitting is repeated.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
from pathlib import Path
import argparse,json,pickle,hashlib,platform,sys
import multiprocessing as mp
import numpy as np
import cv2,scipy,pycolmap
from scipy.spatial import cKDTree
from eth3d_check import read_aligned_scans
from experiment_common import grade,prepare_scan_metrics
from incremental_sfm import IncrementalConfig,incremental_sfm
from two_view_init import initialize_seed,SeedInitializationError
from run_order_experiment import reorder
from features import build_tracks
from run_intrinsics_experiment import colmap_poses_points,colmap_K

_DATA={}
def event(**kw):
    print("::orx:: "+json.dumps(kw),flush=True)
def task_key(job):
    return "_".join(map(str,job))

def run_job(job):
    intrinsics,matching,order_name,schedule,run,window=job
    A=_DATA["handoffs"][intrinsics]; gt=_DATA["gt"]
    n=len(A["keypoints"]); order=list(range(n))
    if order_name=="shuffled":order=list(np.random.default_rng(run).permutation(n))
    kp,K,matches,gtr=reorder(A,gt,order)
    if matching=="sequential":
        matches={(i,j):m for (i,j),m in matches.items() if j-i<=window}
    tracks,_=build_tracks(matches)
    result={"intrinsics":intrinsics,"matching":matching,"order":order_name,
            "schedule":schedule,"run":run,"window":window,
            "n_pairs":len(matches),"n_tracks":len(tracks)}
    cv2.setRNGSeed(-1)
    try:
        if intrinsics=="gt" and matching=="exhaustive" and order_name=="original":
            seed=_DATA["seed"]; sp=tuple(seed["seed_pair"])
            seedposes,seedpoints=seed["camera_poses"],seed["points3d"]
        else:
            seedposes,seedpoints,sp,_=initialize_seed(K,kp,matches,tracks)
        config=IncrementalConfig(random_seed=run,ba_at_end=(schedule=="end"))
        poses,points,logs=incremental_sfm(K,kp,tracks,seedposes,seedpoints,config)
        result["seed_pair_original_ids"]=[int(order[i]) for i in sp]
        result.update(grade(poses,points,logs,gtr,n,_DATA["scan"],_DATA["tree"],
                            _DATA["reference"]))
        name=task_key(job)+".pkl"
        with (_DATA["out"]/"reconstructions"/name).open("wb") as f:
            pickle.dump({"poses":poses,"points":points,"gt_poses":gtr,
                         "logs":logs,"config":config,"condition":job},f)
        result["reconstruction_file"]="reconstructions/"+name
        if result.get("chamfer_n_reference")!=len(_DATA["reference"][0]):
            raise AssertionError("Different reference support")
    except SeedInitializationError as e:
        result["error"]=str(e)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",default="/home/saumya/mr/eth3d")
    ap.add_argument("--output",default="/home/saumya/mr/eth3d/fixed_reference")
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    root=Path(args.data_root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/"reconstructions").mkdir(exist_ok=True)
    event(phase="reference",step=0,of=1,unit="reference sets")
    base=root/"full_run"/"courtyard_scale0.25"
    load=lambda p:pickle.load(open(p,"rb"))
    gtA=load(str(base)+".pkl");gt=load(str(base)+"_gt_EVAL_ONLY.pkl")["gt_poses"]
    estimated=load(root/"colmap_work"/"courtyard_colmapK_scale0.25.pkl")
    scan=read_aligned_scans(str(root/"scan"/"courtyard"/"dslr_scan_eval"))
    print("Full scan points",len(scan),flush=True)
    reference=prepare_scan_metrics(scan);tree=cKDTree(scan)
    np.save(out/"fixed_reference_scan.npy",reference[0])
    digest=hashlib.sha256(reference[0].tobytes()).hexdigest()
    print("FIXED_REFERENCE",len(reference[0]),digest,flush=True)
    _DATA.update(handoffs={"gt":gtA,"colmap":estimated},gt=gt,
                 seed=load(str(base)+"_seed.pkl"),scan=scan,tree=tree,
                 reference=reference,out=out)
    event(step=1,of=1,m={"reference_points":len(reference[0])})
    jobs=[]
    for intr in ("gt","colmap"):
        for sch in ("none","end"):
            for run in range(5):jobs.append((intr,"exhaustive","original",sch,run,0))
    for sch in ("none","end"):
        for run in range(5):jobs.append(("gt","exhaustive","shuffled",sch,run,0))
    for window in (3,5):
        for order in ("original","shuffled"):
            for sch in ("none","end"):
                for run in range(5):jobs.append(("gt","sequential",order,sch,run,window))
    assert len(jobs)==70
    event(phase="reconstruct",step=0,of=len(jobs),unit="conditions")
    results=[]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for done,r in enumerate(pool.imap_unordered(run_job,jobs),1):
            results.append(r)
            print("RESULT",json.dumps(r),flush=True)
            event(step=done,of=len(jobs),m={"completed_conditions":done})
            (out/"partial_results.json").write_text(json.dumps(results,indent=2))
    failures=[r for r in results if "error" in r]
    if failures:raise RuntimeError(f"{len(failures)} conditions failed")
    event(phase="export",step=0,of=1,unit="exports")
    # Re-score existing COLMAP models, without fitting them again.
    colmap=[]
    for name in ("colmap_selfcalib","colmap_gtK"):
        reconstruction=pycolmap.Reconstruction(str(root/"colmap_work"/name/"sparse"/"0"))
        poses,points=colmap_poses_points(reconstruction)
        row={"method":name,"image_size":[1550,1032]}
        row.update(grade(poses,points,None,gt,len(gt),scan,tree,reference))
        colmap.append(row);print("COLMAP",json.dumps(row),flush=True)
    original=json.loads((root/"full_run"/"results"/"courtyard_intrinsics_experiment.json").read_text())
    intrinsics={"protocol":{"name":"fixed_full_reference_v1","reference_sha256":digest,
          "n_reference":len(reference[0]),"voxel_m":.05,
          "support":"entire supplied aligned evaluation scan","crop":None,
          "distance":"mean unsquared Euclidean NN in both directions, average",
          "run_id":os.environ.get("ORX_RUN_ID"),"source_commit":os.environ.get("ORX_COMMIT")},
          "intrinsics":original["intrinsics"],"colmap":colmap,
          "runs":[r for r in results if r["order"]=="original" and r["matching"]=="exhaustive"]}
    (out/"courtyard_intrinsics_experiment.json").write_text(json.dumps(intrinsics,indent=2))
    for w in (3,5):
        rows=[r for r in results if r["intrinsics"]=="gt" and
              (r["matching"]=="exhaustive" or r["window"]==w)]
        assert len(rows)==40
        (out/f"courtyard_order_experiment_window{w}.json").write_text(
            json.dumps({"window":w,"protocol":intrinsics["protocol"],"runs":rows},indent=2))
    report={"protocol":intrinsics["protocol"],"python":sys.version,
            "numpy":np.__version__,"scipy":scipy.__version__,"opencv":cv2.__version__,
            "pycolmap":pycolmap.__version__,"conditions":len(results),"failures":len(failures)}
    (out/"manifest.json").write_text(json.dumps(report,indent=2))
    assert all(r["chamfer_n_reference"]==len(reference[0]) for r in results+colmap)
    event(step=1,of=1,m={"completed_conditions":len(results),"valid_reference":1})
    print("FINAL_MANIFEST",json.dumps(report),flush=True)

if __name__=="__main__":main()
