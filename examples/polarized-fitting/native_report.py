"""Run the applicable 4.1.6 polarized comparefits actions for compact DIS fits."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from validphys import comparefittemplates
from validphys.scripts.vp_comparefits import CompareFitApp


class SmallEnsembleCompareFit(CompareFitApp):
    """Reuse the native app, report providers and subtemplates."""

    def __init__(self, templates):
        super().__init__()
        self.templates = Path(templates)

    def get_commandline_arguments(self, cmdline=None):
        args = super().get_commandline_arguments(cmdline)
        if not args["use_polarized"] or args["lite"]:
            raise ValueError("use --use_polarized with the polarized template")
        official = Path(comparefittemplates.template_pol_path)
        for path in official.parent.iterdir():
            if path.suffix in {".md", ".yaml"}:
                shutil.copy2(path, self.templates)
        template = self.templates / "report_pol.md"
        content = template.read_text()
        spin = "{@with SpinMoments@}\n{@pdfs plot_polarized_momentum@}\n{@endwith@}"
        plots = (
            "{@with matched_datasets_from_dataspecs@}\n"
            "[Plots for {@dataset_name@}]({@dataset_report report@})\n"
            "{@endwith@}"
        )
        replacements = {
            spin: "The correlated-spin ellipse is omitted for this small-ensemble diagnostic.",
            plots: ("The compact DIS plot metadata cannot render the native dataset subreports. "
                    "See the [saved data comparison](../figures/dis-data-comparison.png)."),
        }
        for original, note in replacements.items():
            if content.count(original) != 1:
                raise ValueError("unexpected polarized comparefits template")
            content = content.replace(original, note)
        template.write_text(content)
        args["config_yml"] = self.templates / official.name
        return args


if __name__ == "__main__":
    with TemporaryDirectory(prefix="pdf47b-comparefits-") as temporary:
        SmallEnsembleCompareFit(temporary).main()
