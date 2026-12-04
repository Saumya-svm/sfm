"""Integrate the completed fixed-reference reevaluation into the report."""
from pathlib import Path
import json,pickle,re,statistics,shutil
import numpy as np
R=Path(__file__).resolve().parent
E=R/"report/evidence"
F=Path("/home/saumya/mr/eth3d/fixed_reference")
def med(rows,k,scale=1):
    a=[r[k]*scale for r in rows if r.get(k) is not None]
    if not a:raise ValueError(k)
    return statistics.median(a)
def f(rows,k,n=2,scale=1):return format(med(rows,k,scale),f".{n}f")
def select(rows,**kw):return [r for r in rows if all(r.get(k)==v for k,v in kw.items())]
def section(s,start,end,text):
    a=s.index(start);b=s.index(end,a);return s[:a]+text+"\n\n"+s[b:]
def table(s,heading,rows):
    a=s.index(r"\midrule",s.index(heading))+len(r"\midrule");b=s.index(r"\bottomrule",a)
    return s[:a]+"\n"+"\n".join(rows)+"\n"+s[b:]
def remove_prompts(s):
    while r"\yours{" in s:
        a=s.index(r"\yours{");i=a+7;depth=1
        while depth:
            c=s[i]
            if c=="{" and s[i-1]!="\\":depth+=1
            if c=="}" and s[i-1]!="\\":depth-=1
            i+=1
        s=s[:a]+s[i:]
    return s
def main():
    manifest=json.loads((F/"manifest.json").read_text())
    assert manifest["conditions"]==70 and manifest["failures"]==0
    for name in ("courtyard_intrinsics_experiment.json","courtyard_order_experiment_window3.json","courtyard_order_experiment_window5.json"):
        data=json.loads((F/name).read_text())
        assert all(r["chamfer_n_reference"]==manifest["protocol"]["n_reference"] for r in data["runs"])
        shutil.copy2(F/name,E/name)
    I=json.loads((E/"courtyard_intrinsics_experiment.json").read_text())
    O=json.loads((E/"courtyard_order_experiment_window3.json").read_text())
    W=json.loads((E/"courtyard_order_experiment_window5.json").read_text())
    T=json.loads((E/"truck_every3_order_experiment_window3.json").read_text())
    gt=pickle.load(open("/home/saumya/mr/tnt/run/truck_every3_scale1.0_gt_EVAL_ONLY.pkl","rb"))["gt_poses"]
    C=np.array([-a.T@b for a,b in gt.values()]);extent=float(np.linalg.norm(np.ptp(C,axis=0)))
    for row in T["runs"]:
        row["reference_camera_extent"]=extent
        row["pose_metric_valid"]=row.get("position_median") is not None
        if row["pose_metric_valid"]:
            row["position_median_percent"]=100*row["position_median"]/extent
            row["position_max_percent"]=100*row["position_max"]/extent
    T["protocol"]={"reference_camera_extent":extent,"position_normalization":"fixed full reference camera extent","reference_type":"COLMAP poses","minimum_alignment_cameras":3}
    (E/"truck_every3_order_experiment_window3.json").write_text(json.dumps(T,indent=2)+"\n")
    shutil.copy2(F/"manifest.json",E/"fixed_reference_manifest.json")
    p=R/"report/final_report.tex";s=p.read_text()
    s=s.replace(r"\usepackage{xcolor}"+"\n","").replace(r"\newcommand{\yours}[1]{\textcolor{red}{[WRITE: #1]}}"+"\n","")
    s=remove_prompts(s);s=re.sub(r"^%.*\n","",s,flags=re.M)
    setup=r"""\section{Experimental Setup}
\subsection{Datasets and Preprocessing}
Courtyard from ETH3D provides 38 calibrated images and an aligned evaluation scan~\cite{schops2017eth3d}. Our images are resized by 0.25 to approximately $1551\times1034$ pixels, with intrinsics scaled identically. COLMAP copies are cropped at the top-left to a common $1550\times1032$ size without shifting the coordinate origin. This small boundary difference and each system's own feature/matching implementation make the comparison a system-level evaluation.

We also use Truck from Tanks and Temples~\cite{knapitsch2017tanks}: every third frame gives 84 of 251 undistorted views at $979\times546$. COLMAP poses are the reference for this subset, not independent metric ground truth. Truck has no scan evaluation. Figure~\ref{fig:scene} in Appendix~\ref{app:overview} illustrates courtyard.

\subsection{Evaluation Metrics}
We report registered images, point count and mean Euclidean pixel reprojection error over retained observations. Camera centres are $\mathbf C_i=-R_i^\top\mathbf t_i$. A least-squares similarity aligns estimated centres to reference centres, giving position errors in cm for courtyard. Truck errors are percentages of the full 84-view reference camera extent, fixed at 13.045 reference units across all conditions.

Rotation uses a separate orientation-frame fit: project $\sum_i(R_i^{\mathrm{ref}})^\top R_i$ onto $\mathrm{SO}(3)$ to obtain $A_R$, then compare $R_iA_R^\top$ with $R_i^{\mathrm{ref}}$. Errors describe registered views only; fewer than three reference correspondences cannot be aligned. Coverage and valid-run counts therefore accompany conditional pose errors.

Sparse points are transformed by the centre-based similarity. We retain the median distance to the original full-resolution scan as a one-way accuracy statistic. Chamfer uses a separate fixed set $S$: the \emph{entire} aligned evaluation scan, voxel-downsampled once at 5 cm, identically for every method and both directions:
\begin{equation}
 C(P,S)=\frac12\left[
 \frac1{|P|}\sum_{\mathbf p\in P}\min_{\mathbf s\in S}\|\mathbf p-\mathbf s\|_2+
 \frac1{|S|}\sum_{\mathbf s\in S}\min_{\mathbf p\in P}\|\mathbf s-\mathbf p\|_2
 \right].
 \label{eq:chamfer}
\end{equation}
Distances are unsquared Euclidean norms. The two terms are mean accuracy and completeness. No reference crop depends on the prediction. This global mean score is sensitive to outliers and missing coverage, including scan regions outside the photographed area.

\subsection{Controlled Comparisons and Repetitions}
The baseline disables BA; the main refined variant uses BA at the end. Schedule studies reuse a handoff and seed. The forced poor pair $(0,24)$ uses relaxed parallax and cross-view checks, a combined intervention rather than an isolated baseline-length change.

COLMAP runs once with supplied per-image intrinsics held fixed and once self-calibrating a shared pinhole camera. Our calibration experiment uses supplied per-image $K$ or COLMAP's shared estimate, fixed during our BA. Verification and tracks are rebuilt with estimated $K$, so the intervention is end-to-end calibration rather than BA alone.

Original image order is compared with five permutations. Exhaustive matching retains all verified pairs; sequential matching retains pairs within three positions and rebuilds tracks. Courtyard additionally tests window five. Seed and next-image selection remain automatic: permuting inputs is not forcing a registration sequence. Run index controls permutation and PnP randomness.

Schedules, calibration and order conditions have five runs (seeds 0--4); the top-ten study has three. Entries are medians over runs. Position/rotation medians and maximum position error are first calculated over registered cameras within a run. Separate valid counts identify conditions with alignment failures."""
    s=section(s,r"\section{Experimental Setup}",r"\section{Results and Ablation Studies}",setup)
    # Main comparison.
    rows=[]
    for label,rs in [
       ("Ours, supplied $K$, no BA",select(I["runs"],intrinsics="gt",schedule="none")),
       ("Ours, supplied $K$, BA at end",select(I["runs"],intrinsics="gt",schedule="end")),
       ("COLMAP, supplied $K$",select(I["colmap"],method="colmap_gtK")),
       ("COLMAP, self-calibrated",select(I["colmap"],method="colmap_selfcalib"))]:
        rows.append(" & ".join([label,f(rs,"position_median",2,100),f(rs,"position_max",2,100),f(rs,"rotation_median_deg",3),f(rs,"chamfer",1,100)])+" "+r"\\")
    s=table(s,r"\subsection{Main Result}",rows)
    a=s.index(r"\subsection{Main Result}");b=s.index(r"\begin{table}",a)
    s=s[:a]+r"""\subsection{Main Result}
Table~\ref{tab:main} compares full courtyard reconstructions: all methods register every view. End-only BA improves our camera accuracy; the supplied-calibration COLMAP model provides a strong pose reference. Independent correspondence pipelines and minor crop differences prevent attributing the gap to a single component. Chamfer evaluates sparse-cloud accuracy and coverage against the common full scan, rather than measuring pose error. Figure~\ref{fig:ba_schedule} and Appendix~\ref{app:schedules} retain the separate BA schedule study.

"""+s[b:]
    s=s.replace("COLMAP: one run on the same downscaled images.","COLMAP: one run per calibration setting. Chamfer uses one common full reference scan.")
    # Intrinsics.
    rows=[]
    for title,k in [("Supplied","gt"),("COLMAP estimate","colmap")]:
        for label,sch in [("None","none"),("At end","end")]:
            rs=select(I["runs"],intrinsics=k,schedule=sch)
            rows.append(" & ".join([title,label,f(rs,"position_median",2,100),f(rs,"position_max",2,100),f(rs,"rotation_median_deg",3),f(rs,"scan_median",2,100),f(rs,"chamfer",1,100)])+" "+r"\\")
    s=table(s,r"\subsection{Ground-Truth vs Estimated Intrinsics}",rows)
    s=s.replace("within 0.11\\% of the ground truth","within 0.11\\% of the mean supplied focal length")
    rs0=select(I["runs"],intrinsics="colmap",schedule="none");rs1=select(I["runs"],intrinsics="colmap",schedule="end")
    paragraph=(f"The shared estimate is close to the mean supplied focal length, but its principal point differs by {I['intrinsics']['principal_point_offset_px']:.1f} pixels. "
       f"Our median position error with this calibration changes from {f(rs0,'position_median',2,100)} to {f(rs1,'position_median',2,100)} cm with end-only BA. "
       "Joint refinement improves the estimate without removing sensitivity to fixed calibration. The experiment changes calibration sharing, parameters and verification inputs together; it cannot isolate a focal-length or principal-point effect.\n\n")
    s=s.replace(r"\subsection{Image Order}",paragraph+r"\subsection{Image Order}",1)
    # Order rows, including valid-run qualifiers.
    rows=[]
    for match in ("exhaustive","sequential"):
      for order in ("original","shuffled"):
       for sch in ("none","end"):
        co=select(O["runs"],matching=match,order=order,schedule=sch)
        tr=select(T["runs"],matching=match,order=order,schedule=sch)
        tag=r"$^\dagger$" if sum(x.get("position_median") is not None for x in tr)<5 else ""
        rows.append(" & ".join([match.capitalize(),order.capitalize(),"None" if sch=="none" else "At end",f(co,"n_registered",0)+"/38",f(co,"position_median",2,100),f(co,"rotation_median_deg",3),f(tr,"n_registered",0)+"/84",f(tr,"position_median_percent")+tag,f(tr,"rotation_median_deg",3)+tag])+" "+r"\\")
    s=table(s,r"\subsection{Image Order}",rows)
    s=s.replace("Truck errors are in \\% of the camera extent.","Truck percentages use the fixed full-reference extent. $\\dagger$: pose metrics use 3/5 alignable runs; registration uses all five.")
    paragraph=r"""Exhaustive matching registers all views under both input orders on both scenes; sequential matching loses substantial coverage. In shuffled sequential Truck runs, only three runs have enough cameras for alignment. Conditional pose errors on these small surviving subsets do not establish a better reconstruction. Increasing the courtyard window from three to five changes median shuffled registration from 11 to 29 views, still below full coverage. Shuffling changes neighbourhoods, tracks and potentially the seed; exhaustive-order differences can also reflect reindexing and stochastic estimation.

"""
    s=s.replace(r"\subsection{Tanks and Temples: Truck}",paragraph+r"\subsection{Tanks and Temples: Truck}",1)
    rows=[]
    for label,sch in [("None","none"),("At end","end")]:
        rs=select(T["runs"],matching="exhaustive",order="original",schedule=sch)
        rows.append(" & ".join([label,f(rs,"n_registered",0)+"/84",f"{int(med(rs,'n_points')):,}",f(rs,"position_median_percent"),f(rs,"position_max_percent"),f(rs,"rotation_median_deg",3)])+" "+r"\\")
    s=table(s,r"\subsection{Tanks and Temples: Truck}",rows)
    tn=select(T["runs"],matching="exhaustive",order="original",schedule="none")
    te=select(T["runs"],matching="exhaustive",order="original",schedule="end")
    paragraph=(f"Both variants register all 84 sampled views. End-only BA changes median position error from {f(tn,'position_median_percent')}\\% to {f(te,'position_median_percent')}\\% of the fixed reference extent and reduces rotation error. "
       "This measures closer agreement with COLMAP poses, not absolute real-world accuracy. Its scale-normalised effect should not be compared directly with courtyard's centimetre errors.\n\n")
    s=s.replace(r"\section{Conclusion}",paragraph+r"\section{Conclusion}",1)
    s=section(s,r"\section{Conclusion}",r"\clearpage",r"""\section{Conclusion}
We implemented incremental SfM from features through robust initialisation, multiview reconstruction and BA. Seed evaluation demonstrates why reprojection error alone is insufficient. BA improves measured accuracy with schedule-dependent tradeoffs; fixed-intrinsics refinement retains calibration sensitivity. Sequential matching can sacrifice coverage under the tested orders. Truck extends the evidence to a second scene using COLMAP references. A common full-scan Chamfer protocol complements camera errors with a coverage-sensitive sparse-cloud measure.""")
    s=section(s,r"\section{Limitations and Future Work}",r"\clearpage",r"""\section{Limitations and Future Work}
Scene diversity remains limited. Truck uses a sampled sequence and COLMAP-derived poses rather than independent ground truth. External COLMAP comparisons have no repeated-run uncertainty, while correspondence-pipeline and boundary-crop differences limit attribution to individual components. The estimated-calibration intervention changes several parameters and verification together.

Sparse clouds do not represent full surfaces. Full-scan Chamfer penalises scan regions outside image coverage and is sensitive to density and outliers; it is not a dense benchmark completeness score. Camera errors on partial reconstructions describe only surviving views, with weak alignment when few remain. The poor-seed test also changes admission checks. Future work should broaden independent references, separate calibration/matching interventions and evaluate visibility regions defined independently of predictions.""")
    a=s.index(r"\begin{abstract}")+len(r"\begin{abstract}");b=s.index(r"\end{abstract}",a)
    abstract=r"""We implement incremental structure from motion with SIFT correspondences, robust two-view initialisation, PnP registration, multiview triangulation and bundle adjustment (BA). ETH3D courtyard experiments examine seed geometry, BA frequency, calibration and image order; a sampled Tanks and Temples Truck sequence provides a second scene. Across five courtyard runs with supplied calibration, end-only BA reduces median camera-position error from 1.25 to 0.60 cm. Estimated intrinsics and sequential matching expose calibration sensitivity and incomplete registration. Point-cloud comparisons use an unsquared symmetric Chamfer distance against one fixed full evaluation scan."""
    s=s[:a]+"\n"+abstract+"\n"+s[b:]
    s=s.replace("We study how joint refinement changes accuracy, whether BA frequency matters, and how seed quality interacts with BA.","We study seed geometry, joint refinement, calibration sensitivity and image-order effects, and extend the evaluation to a Truck subset.")
    s=re.sub(r"\n{3,}","\n\n",s)
    for word in (r"\yours","WRITE:","TODO","pending","/home/"):assert word not in s,word
    p.write_text(s)
    prov=json.loads((E/"provenance.json").read_text());prov["fixed_reference_validation"]=manifest
    (E/"provenance.json").write_text(json.dumps(prov,indent=2)+"\n")
    print("Integrated final comparisons; fixed Truck extent",extent)
if __name__=="__main__":main()
