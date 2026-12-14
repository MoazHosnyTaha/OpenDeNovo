"""Target step: PDB in, binding site and settings out."""

from __future__ import annotations

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opendenovo.automation import AutoRequest
from opendenovo.gui.editors import PathEditor
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.service import inspect_structure, prepare_structure, suggest_config


class TargetPage(QWidget):
    """Start from a PDB ID or file: inspect it, prepare the receptor, and let the
    planner fill every setting (which you can then change on the other pages)."""

    def __init__(self, model: ConfigModel, runner: JobRunner) -> None:
        super().__init__()
        self.model = model
        self.runner = runner
        self._last_task = ""

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Give a PDB ID (e.g. 1AQ1) or a .pdb file. “Auto-suggest settings” "
            "picks the workflow, binding site, references and generator for you and "
            "fills every page; change whatever you like afterwards."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        box = QGroupBox("Structure")
        form = QFormLayout(box)
        self.pdb = QLineEdit()
        self.pdb.setPlaceholderText("1AQ1 or /path/to/structure.pdb")
        self.out = PathEditor("Output folder")
        self.chain = QLineEdit()
        self.chain.setPlaceholderText("auto")
        self.ligand = QLineEdit()
        self.ligand.setPlaceholderText("auto (e.g. STU or STU:A:400)")
        self.padding = QDoubleSpinBox()
        self.padding.setRange(0, 20)
        self.padding.setValue(6.0)
        self.padding.setSuffix(" Å")
        self.ph = QDoubleSpinBox()
        self.ph.setRange(0, 14)
        self.ph.setValue(7.4)
        self.offline = QCheckBox("Offline (no downloads; needs a local file)")
        form.addRow("PDB ID or file *", self.pdb)
        form.addRow("Output folder", self.out)
        form.addRow("Chain", self.chain)
        form.addRow("Binding-site ligand", self.ligand)
        form.addRow("Box padding", self.padding)
        form.addRow("pH", self.ph)
        form.addRow("", self.offline)
        layout.addWidget(box)

        plan = QGroupBox("Planner")
        pform = QFormLayout(plan)
        self.mode = QComboBox()
        self.mode.addItems(["auto", "sbdd", "lbdd", "hybrid"])
        self.preset = QComboBox()
        self.preset.addItems(["quick", "standard", "thorough"])
        self.preset.setCurrentText("standard")
        self.engine = QComboBox()
        self.engine.addItems(["auto", "genetic_brics", "reinvent4"])
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda", "cpu"])
        self.jobs = QSpinBox()
        self.jobs.setRange(1, 256)
        self.jobs.setValue(4)
        self.chembl = QCheckBox("Fetch known actives from ChEMBL")
        self.chembl.setChecked(True)
        pform.addRow("Workflow", self.mode)
        pform.addRow("Effort", self.preset)
        pform.addRow("Generator", self.engine)
        pform.addRow("Device", self.device)
        pform.addRow("CPU workers", self.jobs)
        pform.addRow("", self.chembl)
        layout.addWidget(plan)

        buttons = QHBoxLayout()
        self.inspect_btn = QPushButton("Inspect structure")
        self.prepare_btn = QPushButton("Prepare receptor only")
        self.suggest_btn = QPushButton("Auto-suggest settings")
        self.suggest_btn.setDefault(True)
        for b in (self.inspect_btn, self.prepare_btn, self.suggest_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.inspect_btn.clicked.connect(self.inspect)
        self.prepare_btn.clicked.connect(self.prepare)
        self.suggest_btn.clicked.connect(self.suggest)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Sites found, decisions and reasons appear here.")
        layout.addWidget(self.log, 1)

        runner.progress.connect(self._on_progress)
        runner.finished.connect(self._on_finished)
        runner.started.connect(lambda: self._set_busy(True))

    # ------------------------------------------------------------------ helpers
    def _set_busy(self, busy: bool) -> None:
        for b in (self.inspect_btn, self.prepare_btn, self.suggest_btn):
            b.setEnabled(not busy)

    def _request(self) -> AutoRequest | None:
        try:
            req = AutoRequest(
                pdb=self.pdb.text().strip(),
                output_dir=self.out.value().strip() or None,
                chain=self.chain.text().strip() or None,
                ligand=self.ligand.text().strip() or None,
                box_padding=self.padding.value(),
                ph=self.ph.value(),
                offline=self.offline.isChecked(),
                mode=self.mode.currentText(),
                preset=self.preset.currentText(),
                engine=self.engine.currentText(),
                device=self.device.currentText(),
                n_jobs=self.jobs.value(),
                use_chembl=self.chembl.isChecked(),
            )
        except ValidationError as exc:
            self._say("; ".join(e["msg"] for e in exc.errors()), error=True)
            return None
        if not req.pdb:
            self._say("Enter a PDB ID or choose a .pdb file first.", error=True)
            return None
        return req

    def _say(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: #b91c1c;" if error else "")

    def _on_progress(self, event: object) -> None:
        if self._last_task:
            self.status.setText(f"{event.message}")  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ actions
    def inspect(self) -> None:
        pdb = self.pdb.text().strip()
        if not pdb:
            self._say("Enter a PDB ID or choose a .pdb file first.", error=True)
            return
        offline = self.offline.isChecked()
        self._last_task = "inspect"
        self._say("Reading structure…")
        self.runner.run(
            lambda emit, cancel: inspect_structure(pdb, offline=offline), "inspect"
        )

    def prepare(self) -> None:
        req = self._request()
        if req is None:
            return
        self._last_task = "prepare"
        self._say("Preparing receptor…")
        self.runner.run(
            lambda emit, cancel: prepare_structure(req, emit, cancel), "prepare"
        )

    def suggest(self) -> None:
        req = self._request()
        if req is None:
            return
        self._last_task = "suggest"
        self._say("Planning (downloads the structure and reference ligands)…")
        self.runner.run(
            lambda emit, cancel: suggest_config(req, emit, cancel), "suggest"
        )

    # ------------------------------------------------------------------ results
    def _on_finished(self, job: object) -> None:
        task, self._last_task = self._last_task, ""
        if not task:
            return
        self._set_busy(False)
        if job.state != "completed":  # type: ignore[attr-defined]
            self._say(f"Failed: {job.error}", error=True)  # type: ignore[attr-defined]
            return
        result = job.result  # type: ignore[attr-defined]
        if task == "inspect":
            self._show_inspection(result)
        elif task == "prepare":
            self._show_prepared(result)
        elif task == "suggest":
            self._apply_suggestion(result)

    def _show_inspection(self, info: dict) -> None:
        lines = [f"{info['pdb_id']}  {info.get('title') or ''}".strip()]
        lines.append(f"Chains: {', '.join(info['chains']) or '-'}")
        lines.append("Ligand sites (best first):")
        for site in info["sites"]:
            lines.append(
                f"  {site['key']}: {site['heavy_atoms']} heavy atoms, "
                f"{site['protein_contacts']} protein contacts"
            )
        if info.get("recommended_site"):
            lines.append(f"Recommended: {info['recommended_site']}")
            if not self.ligand.text().strip():
                self.ligand.setPlaceholderText(info["recommended_site"].split(":")[0])
        self.log.setPlainText("\n".join(lines))
        self._say("Structure read.")

    def _show_prepared(self, out: dict) -> None:
        t = out["target"]
        lines = [f"Receptor prepared in {out['output_dir']}/target"]
        lines.append(f"Binding site: {t['ligand']['key']}")
        lines.append(f"Box centre {t['box_center']}  size {t['box_size']}")
        lines += [
            f"• {d['name']}: {d['value']}\n    {d['reason']}" for d in out["decisions"]
        ]
        lines += [f"⚠ {w}" for w in out["warnings"]]
        self.log.setPlainText("\n".join(lines))
        self._say("Receptor ready.")

    def _apply_suggestion(self, suggestion: object) -> None:
        cfg = suggestion.config  # type: ignore[attr-defined]
        self.model.load(cfg)
        lines = ["Settings filled in. Why:"]
        lines += [
            f"• {d.name}: {d.value}\n    {d.reason}"
            for d in suggestion.decisions  # type: ignore[attr-defined]
        ]
        lines += [f"⚠ {w}" for w in suggestion.warnings]  # type: ignore[attr-defined]
        self.log.setPlainText("\n".join(lines))
        self._say(
            f"Done. Settings are on the other pages; review them, then press Run. "
            f"(Files in {suggestion.output_dir})"  # type: ignore[attr-defined]
        )
