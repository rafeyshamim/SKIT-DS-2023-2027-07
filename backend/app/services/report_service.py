from typing import Optional, Dict, Any
from app.models.sql.scan import CTScan
from app.models.sql.patient import Patient
from app.models.sql.inference import InferenceRun
from app.services.model_service import PLACEHOLDER_MODEL_VERSION


class ReportService:
    """
    Automated Diagnostic Clinical Report Generator.
    Synthesizes patient demographic information, imaging acquisition details,
    and the output of the 3D CNN into a structured text. It contains only values that were
    really computed; everything else is listed as "not measured".
    """

    @staticmethod
    def generate_clinical_report(
        patient: Patient,
        scan: CTScan,
        inference_run: Optional[InferenceRun] = None,
        inference_doc: Optional[Dict[str, Any]] = None,
        radiologist_name: str = "Dr. AI Diagnostic System, M.D."
    ) -> Dict[str, str]:
        
        technique = (
            "Uploaded chest CT volume. A 28 x 28 x 28 mm crop with 1 mm voxels was given to a 3D CNN. "
            "Scanner settings are not read from the file."
        )

        clinical_history = (
            patient.medical_history_notes or 
            f"Patient {patient.full_name}, age evaluated for chest symptoms or lung nodule screening."
        )

        if inference_run and inference_run.model_version == PLACEHOLDER_MODEL_VERSION:
            findings = (
                "The stored inference run was made before a trained model was available. "
                "Its values are placeholders and are not used in this report."
            )
            impression = "No model result. Please run the inference again."
            recommendations = "Run the inference again, then create a new report."
        elif inference_run and inference_run.primary_prediction:
            doc = inference_doc or {}
            pred = inference_run.primary_prediction
            malignant = (doc.get("class_probabilities") or {}).get("Malignant")
            threshold = doc.get("decision_threshold")
            score_text = f"malignant score {malignant:.2f}" if malignant is not None else "score not stored"
            if threshold is not None:
                score_text += f", decision threshold {threshold:.2f}"

            centre = (doc.get("analysed_region") or {}).get("center_voxel")
            region_text = (
                f"28 x 28 x 28 mm around voxel z={centre['z']:g}, y={centre['y']:g}, x={centre['x']:g}"
                if centre else "not stored"
            )
            findings = (
                f"1. AUTOMATIC ANALYSIS: One crop was classified by {inference_run.model_name} "
                f"{inference_run.model_version}: {pred} ({score_text}).\n"
                f"2. ANALYSED REGION: {region_text}. The rest of the scan was not analysed.\n"
                f"3. NOT MEASURED: number of nodules, nodule volume, lung volume, spiculation, calcification, "
                f"pleura, mediastinum. The software has no method for these."
            )
            notes = doc.get("warnings") or []
            if notes:
                findings += "\n4. NOTES:\n" + "\n".join(f"   - {note}" for note in notes)
            impression = (
                f"Model output for the analysed crop: {pred} ({score_text}). "
                f"This is not a diagnosis. A radiologist has to review the images."
            )
            recommendations = (
                "The software gives no treatment or follow-up advice. For the follow-up of lung nodules, a "
                "clinician can use the Fleischner Society guidelines, which need the measured nodule size "
                "and the risk factors of the patient."
            )
        else:
            findings = "Awaiting automated 3D CNN inference execution."
            impression = "Preliminary report pending volumetric deep learning analysis."
            recommendations = "Execute inference pipeline to obtain AI quantitative analysis."

        return {
            "technique": technique,
            "clinical_history": clinical_history,
            "findings": findings,
            "impression": impression,
            "recommendations": recommendations,
            "radiologist_name": radiologist_name
        }


report_service = ReportService()
