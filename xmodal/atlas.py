# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""Atlas helpers for AAL2 and Desikan-Killiany (DK, with aseg subcortex): canonical ROI names, lobe assignment,
anatomical names and ROI-value images for brain maps. ROI names end in _L / _R (AAL2 vermis: no suffix)."""
from __future__ import annotations

import re

import nibabel as nib
import numpy as np

LOBES = ["Frontal", "Insula-cingulate", "Medial temporal", "Temporal", "Parietal", "Occipital",
         "Subcortical", "Cerebellum"]

_PREFIXES = {
    "Frontal": ("Precentral", "Frontal", "Rolandic", "Supp_Motor", "Olfactory", "Rectus", "OFC", "Paracentral"),
    "Insula-cingulate": ("Insula", "Cingulate"),
    "Medial temporal": ("Hippocampus", "ParaHippocampal", "Amygdala"),
    "Temporal": ("Fusiform", "Heschl", "Temporal"),
    "Parietal": ("Postcentral", "Parietal", "SupraMarginal", "Angular", "Precuneus"),
    "Occipital": ("Calcarine", "Cuneus", "Lingual", "Occipital"),
    "Subcortical": ("Caudate", "Putamen", "Pallidum", "Thalamus"),
    "Cerebellum": ("Cerebelum", "Vermis"),
}


# DK cortical regions (FreeSurfer names) and aseg subcortical structures
_DK_LOBES = {
    "Frontal": ("superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal", "precentral",
                "paracentral", "frontalpole"),
    "Insula-cingulate": ("insula", "rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                         "isthmuscingulate"),
    "Medial temporal": ("entorhinal", "parahippocampal", "Hippocampus", "Amygdala"),
    "Temporal": ("superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "temporalpole"),
    "Parietal": ("superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"),
    "Occipital": ("lateraloccipital", "lingual", "cuneus", "pericalcarine"),
    "Subcortical": ("Thalamus", "Caudate", "Putamen", "Pallidum", "Accumbens_area"),
    "Cerebellum": ("Cerebellum_Cortex",),
}
_DK_LOBE_OF = {base: lobe for lobe, bases in _DK_LOBES.items() for base in bases}


def canonical_roi(name: str) -> str:
    """Workbook ROI name -> canonical name with hemisphere suffix: DK lh_cuneus -> cuneus_L, aseg Left_Hippocampus ->
    Hippocampus_L; AAL2 names are already canonical."""
    m = re.match(r"^(lh|rh)_(.+)$", name) or re.match(r"^(Left|Right)_(.+)$", name)
    if m:
        return f"{m.group(2)}_{'L' if m.group(1) in ('lh', 'Left') else 'R'}"
    return name


def _base(roi: str) -> str:
    return roi[:-2] if roi.endswith(("_L", "_R")) else roi


def lobe_of(roi: str) -> str:
    lobe = _DK_LOBE_OF.get(_base(roi))
    if lobe:
        return lobe
    for lobe, prefixes in _PREFIXES.items():
        if roi.startswith(prefixes):
            return lobe
    raise ValueError(f"No lobe defined for ROI {roi}")


def hemisphere_of(roi: str) -> str:
    return "L" if roi.endswith("_L") else "R" if roi.endswith("_R") else "M"


def lobe_order(rois: list[str], by_hemisphere: bool = False) -> np.ndarray:
    """Indices that sort ROIs by lobe (LOBES order), optionally left before right within each lobe,
    keeping atlas order otherwise."""
    hemi = {"L": 0, "M": 1, "R": 2}
    rank = [(LOBES.index(lobe_of(r)), hemi[hemisphere_of(r)] if by_hemisphere else 0) for r in rois]
    return np.array(sorted(range(len(rois)), key=lambda i: rank[i]))


def roi_image(values: np.ndarray, atlas_values: np.ndarray, atlas_nii, dilate: int = 0):
    """Volume with each ROI's voxels set to its value (0 elsewhere). With dilate > 0, background voxels within
    that many voxels of an ROI take the value of the nearest ROI voxel, which closes gaps on the surface."""
    from scipy.ndimage import distance_transform_edt

    img = nib.load(str(atlas_nii))
    lab = np.asarray(img.dataobj).astype(int)
    lut = np.zeros(lab.max() + 1)
    lut[np.asarray(atlas_values, int)] = values
    vol = lut[lab]
    if dilate:
        dist, (i, j, k) = distance_transform_edt(lab == 0, return_indices=True)
        grow = (lab == 0) & (dist <= dilate)
        vol[grow] = vol[i[grow], j[grow], k[grow]]
    return nib.Nifti1Image(vol.astype(np.float32), img.affine)


ABBREVIATIONS = {
    "Precentral": "PreCG", "Frontal_Sup_2": "SFG", "Frontal_Mid_2": "MFG", "Frontal_Inf_Oper": "IFGoperc",
    "Frontal_Inf_Tri": "IFGtriang", "Frontal_Inf_Orb_2": "IFGorb", "Rolandic_Oper": "ROL",
    "Supp_Motor_Area": "SMA", "Olfactory": "OLF", "Frontal_Sup_Medial": "SFGmed", "Frontal_Med_Orb": "PFCvm",
    "Rectus": "REC", "OFCmed": "OFCmed", "OFCant": "OFCant", "OFCpost": "OFCpost", "OFClat": "OFClat",
    "Insula": "INS", "Cingulate_Ant": "ACC", "Cingulate_Mid": "MCC", "Cingulate_Post": "PCC",
    "Hippocampus": "HIP", "ParaHippocampal": "PHG", "Amygdala": "AMYG", "Calcarine": "CAL", "Cuneus": "CUN",
    "Lingual": "LING", "Occipital_Sup": "SOG", "Occipital_Mid": "MOG", "Occipital_Inf": "IOG",
    "Fusiform": "FFG", "Postcentral": "PoCG", "Parietal_Sup": "SPG", "Parietal_Inf": "IPG",
    "SupraMarginal": "SMG", "Angular": "ANG", "Precuneus": "PCUN", "Paracentral_Lobule": "PCL",
    "Caudate": "CAU", "Putamen": "PUT", "Pallidum": "PAL", "Thalamus": "THA", "Heschl": "HES",
    "Temporal_Sup": "STG", "Temporal_Pole_Sup": "TPOsup", "Temporal_Mid": "MTG", "Temporal_Pole_Mid": "TPOmid",
    "Temporal_Inf": "ITG",
}


ABBREVIATIONS.update({   # DK and aseg
    "superiorfrontal": "SFG", "rostralmiddlefrontal": "rMFG", "caudalmiddlefrontal": "cMFG",
    "parsopercularis": "IFGoperc", "parstriangularis": "IFGtriang", "parsorbitalis": "IFGorb",
    "lateralorbitofrontal": "lOFC", "medialorbitofrontal": "mOFC", "precentral": "PreCG", "paracentral": "PCL",
    "frontalpole": "FP", "insula": "INS", "rostralanteriorcingulate": "rACC", "caudalanteriorcingulate": "cACC",
    "posteriorcingulate": "PCC", "isthmuscingulate": "ICC", "entorhinal": "ENT", "parahippocampal": "PHG",
    "superiortemporal": "STG", "middletemporal": "MTG", "inferiortemporal": "ITG", "bankssts": "BSTS",
    "fusiform": "FFG", "transversetemporal": "TTG", "temporalpole": "TP", "superiorparietal": "SPG",
    "inferiorparietal": "IPG", "supramarginal": "SMG", "postcentral": "PoCG", "precuneus": "PCUN",
    "lateraloccipital": "LOG", "lingual": "LING", "cuneus": "CUN", "pericalcarine": "PCAL",
    "Accumbens_area": "ACC.nuc", "Cerebellum_Cortex": "CER",
})


def short_name(roi: str) -> str:
    """Standard abbreviation with hemisphere, e.g. Cingulate_Post_L -> PCC.L; cerebellar names are kept."""
    if hemisphere_of(roi) == "M":
        return roi.replace("_", " ")
    base, hemi = roi.rsplit("_", 1)
    return f"{ABBREVIATIONS.get(base, base.replace('_', ' '))}.{hemi}"


FULL_NAMES = {
    "Precentral": "Precentral gyrus", "Frontal_Sup_2": "Superior frontal gyrus",
    "Frontal_Mid_2": "Middle frontal gyrus", "Frontal_Inf_Oper": "IFG, opercular",
    "Frontal_Inf_Tri": "IFG, triangular", "Frontal_Inf_Orb_2": "IFG, orbital", "Rolandic_Oper": "Rolandic operculum",
    "Supp_Motor_Area": "Supplementary motor area", "Olfactory": "Olfactory cortex",
    "Frontal_Sup_Medial": "Medial superior frontal", "Frontal_Med_Orb": "Ventromedial PFC", "Rectus": "Gyrus rectus",
    "OFCmed": "Medial orbitofrontal", "OFCant": "Anterior orbitofrontal", "OFCpost": "Posterior orbitofrontal",
    "OFClat": "Lateral orbitofrontal", "Insula": "Insula", "Cingulate_Ant": "Anterior cingulate",
    "Cingulate_Mid": "Middle cingulate", "Cingulate_Post": "Posterior cingulate", "Hippocampus": "Hippocampus",
    "ParaHippocampal": "Parahippocampal gyrus", "Amygdala": "Amygdala", "Calcarine": "Calcarine cortex",
    "Cuneus": "Cuneus", "Lingual": "Lingual gyrus", "Occipital_Sup": "Superior occipital gyrus",
    "Occipital_Mid": "Middle occipital gyrus", "Occipital_Inf": "Inferior occipital gyrus",
    "Fusiform": "Fusiform gyrus", "Postcentral": "Postcentral gyrus", "Parietal_Sup": "Superior parietal gyrus",
    "Parietal_Inf": "Inferior parietal gyrus", "SupraMarginal": "Supramarginal gyrus", "Angular": "Angular gyrus",
    "Precuneus": "Precuneus", "Paracentral_Lobule": "Paracentral lobule", "Caudate": "Caudate", "Putamen": "Putamen",
    "Pallidum": "Pallidum", "Thalamus": "Thalamus", "Heschl": "Heschl gyrus", "Temporal_Sup": "Superior temporal gyrus",
    "Temporal_Pole_Sup": "Temporal pole, superior", "Temporal_Mid": "Middle temporal gyrus",
    "Temporal_Pole_Mid": "Temporal pole, middle", "Temporal_Inf": "Inferior temporal gyrus",
}


FULL_NAMES.update({   # DK and aseg
    "superiorfrontal": "Superior frontal gyrus", "rostralmiddlefrontal": "Rostral middle frontal",
    "caudalmiddlefrontal": "Caudal middle frontal", "parsopercularis": "IFG, opercular",
    "parstriangularis": "IFG, triangular", "parsorbitalis": "IFG, orbital", "lateralorbitofrontal": "Lateral orbitofrontal",
    "medialorbitofrontal": "Medial orbitofrontal", "precentral": "Precentral gyrus", "paracentral": "Paracentral lobule",
    "frontalpole": "Frontal pole", "insula": "Insula", "rostralanteriorcingulate": "Rostral anterior cingulate",
    "caudalanteriorcingulate": "Caudal anterior cingulate", "posteriorcingulate": "Posterior cingulate",
    "isthmuscingulate": "Isthmus cingulate", "entorhinal": "Entorhinal cortex", "parahippocampal": "Parahippocampal gyrus",
    "superiortemporal": "Superior temporal gyrus", "middletemporal": "Middle temporal gyrus",
    "inferiortemporal": "Inferior temporal gyrus", "bankssts": "Banks of the STS", "fusiform": "Fusiform gyrus",
    "transversetemporal": "Transverse temporal gyrus", "temporalpole": "Temporal pole",
    "superiorparietal": "Superior parietal lobule", "inferiorparietal": "Inferior parietal lobule",
    "supramarginal": "Supramarginal gyrus", "postcentral": "Postcentral gyrus", "precuneus": "Precuneus",
    "lateraloccipital": "Lateral occipital cortex", "lingual": "Lingual gyrus", "cuneus": "Cuneus",
    "pericalcarine": "Pericalcarine cortex", "Accumbens_area": "Nucleus accumbens", "Cerebellum_Cortex": "Cerebellar cortex",
})


def full_name(roi: str) -> str:
    """Anatomical name without hemisphere, e.g. Cingulate_Post_L -> Posterior cingulate."""
    if hemisphere_of(roi) == "M":
        return roi.replace("_", " ")
    base = roi.rsplit("_", 1)[0]
    return FULL_NAMES.get(base, base.replace("_", " "))
