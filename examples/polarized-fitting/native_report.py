"""Run the polarized comparefits template without the small-ensemble spin ellipse."""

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
        if content.count(spin) != 1:
            raise ValueError("unexpected polarized comparefits template")
        note = "The correlated-spin ellipse is omitted for this small-ensemble diagnostic."
        template.write_text(content.replace(spin, note))
        args["config_yml"] = self.templates / official.name
        return args


if __name__ == "__main__":
    with TemporaryDirectory(prefix="pdf47b-comparefits-") as temporary:
        SmallEnsembleCompareFit(temporary).main()
