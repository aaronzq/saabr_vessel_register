"""Compare phase and SIFT transforms on the selected walkthrough pair."""

from vessel_register import signed_pearson, warp_to_reference


def evaluate_transforms(phase, sift):
    """Score both transforms on corrected images, including their common overlap."""
    rows, views = {}, {}
    for method, transform in (("Phase", phase.best), ("SIFT", sift.transform)):
        row = dict(angle_deg=None, dx_px=None, dy_px=None, overlap_pct=None, pearson_r=None,
                   common_pearson_r=None, common_overlap_pct=None,
                   reason="No eligible transform" if method == "Phase" else "No rigid consensus")
        rows[method] = row
        if transform is None:
            continue
        params = transform.angle_deg, transform.dx, transform.dy
        aligned, valid = warp_to_reference(phase.corrected_moving, *params, phase.corrected_reference.shape)
        row.update(angle_deg=params[0], dx_px=params[1], dy_px=params[2],
                   overlap_pct=100 * valid.mean(),
                   pearson_r=signed_pearson(phase.corrected_reference[valid], aligned[valid]), reason="Estimated")
        views[method] = aligned, valid

    if len(views) == 2:
        common = views["Phase"][1] & views["SIFT"][1]
        for method, (aligned, _) in views.items():
            rows[method]["common_overlap_pct"] = 100 * common.mean()
            rows[method]["common_pearson_r"] = signed_pearson(phase.corrected_reference[common], aligned[common])
    return rows, views
