"""Native LHAPDF member setup shared by the moments workflow and direct tools."""

import math


def native_value(obj, name):
    value = getattr(obj, name)
    return value() if callable(value) else value


def load_member(lhapdf, name, member, error_type, positivity):
    # The module factory translates native exceptions to Python.
    pdf = lhapdf.mkPDF(name, member)
    expected_type = "central" if member == 0 else ("replica" if error_type == "replicas" else "error")
    if native_value(pdf, "memberID") != member or native_value(pdf, "type") != expected_type:
        raise ValueError(f"Unexpected LHAPDF member ID or type for {name}/{member}")
    info = pdf.info()
    native_force = int(info.get_entry("ForcePositive", 0))
    if positivity == "signed":
        # Set this on a fresh member before xfxQ caches the value in LHAPDF.
        info.set_entry("ForcePositive", 0)
    return pdf, {
        "member": member,
        "flavours": list(pdf.flavors()),
        "grid_x_min": native_value(pdf, "xMin"),
        "grid_x_max": native_value(pdf, "xMax"),
        "q_min": math.sqrt(native_value(pdf, "q2Min")),
        "q_max": math.sqrt(native_value(pdf, "q2Max")),
        "native_force_positive": native_force,
        "effective_force_positive": int(info.get_entry("ForcePositive", 0)),
        "interpolator": info.get_entry("Interpolator", "logcubic"),
        "extrapolator": info.get_entry("Extrapolator", "continuation"),
    }
