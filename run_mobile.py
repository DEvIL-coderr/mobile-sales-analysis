"""Run only Section 2: Mobile Sales analysis."""
from src.mobile_analysis import run_mobile_analysis
from src.section_runner import run_section


if __name__ == "__main__":
    raise SystemExit(run_section(
        "SECTION 2 - MOBILE SALES DATASET",
        "mobile",
        "mobile_",
        run_mobile_analysis,
    ))
