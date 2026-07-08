"""Generate downloadable PDF prediction reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF


class PredictionReportBuilder:
    """Build patient-level CAD risk reports as PDFs."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_single(self, features: dict[str, Any], prediction: dict[str, Any]) -> Path:
        """Create a PDF report for one prediction."""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"cad_prediction_report_{timestamp}.pdf"
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "CardioInsight-AI Prediction Report", ln=True)
        pdf.set_font("Arial", "", 11)
        pdf.multi_cell(0, 8, "Research decision-support report. Not a medical diagnosis.")
        pdf.ln(4)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Prediction", ln=True)
        pdf.set_font("Arial", "", 11)
        pdf.cell(0, 8, f"Model: {prediction['model']}", ln=True)
        pdf.cell(0, 8, f"Risk Probability: {prediction['risk_probability']:.2%}", ln=True)
        pdf.cell(0, 8, f"Risk Category: {prediction['risk_category']}", ln=True)
        pdf.ln(4)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Input Features", ln=True)
        pdf.set_font("Arial", "", 10)
        for key, value in features.items():
            pdf.cell(0, 6, f"{key}: {value}", ln=True)
        pdf.output(str(path))
        return path

