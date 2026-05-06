"""
Factor explainer for ValueBind.
"""

import torch
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass


@dataclass
class ExplanationResult:
    factor_scores: Dict[str, float]
    component_grades: Dict[str, float]
    confidences: Dict[str, float]
    conflict_detected: bool
    natural_language_explanation: str


class FactorExplainer:
    def __init__(self, model, factor_names: List[str] = None):
        self.model = model
        self.factor_names = factor_names or ["cosmetic", "functional", "authenticity"]
        self.component_names = ["screen", "battery", "body", "camera", "ports"]

    def explain_prediction(
        self,
        factor_scores: Dict[str, torch.Tensor],
        component_grades: Optional[Dict[str, torch.Tensor]] = None,
        confidences: Optional[Dict[str, torch.Tensor]] = None,
        conflict_scores: Optional[Dict[str, torch.Tensor]] = None,
        price_prediction: Optional[float] = None
    ) -> ExplanationResult:
        factor_scores_clean = {
            k: v.item() if torch.is_tensor(v) else v
            for k, v in factor_scores.items()
        }

        component_grades_clean = None
        if component_grades:
            component_grades_clean = {
                k: v.item() if torch.is_tensor(v) else v
                for k, v in component_grades.items()
            }

        confidences_clean = None
        if confidences:
            confidences_clean = {
                k: v.item() if torch.is_tensor(v) else v
                for k, v in confidences.items()
            }

        conflict_detected = False
        if conflict_scores:
            for modality, score in conflict_scores.items():
                score_val = score.item() if torch.is_tensor(score) else score
                if score_val > 0.3:
                    conflict_detected = True
                    break

        nl_explanation = self._generate_natural_language(
            factor_scores_clean,
            component_grades_clean,
            confidences_clean,
            price_prediction
        )

        return ExplanationResult(
            factor_scores=factor_scores_clean,
            component_grades=component_grades_clean,
            confidences=confidences_clean,
            conflict_detected=conflict_detected,
            natural_language_explanation=nl_explanation
        )

    def _generate_natural_language(
        self,
        factor_scores: Dict[str, float],
        component_grades: Optional[Dict[str, float]],
        confidences: Optional[Dict[str, float]],
        price_prediction: Optional[float]
    ) -> str:
        parts = []

        if price_prediction is not None:
            parts.append(f"Estimated price: ${price_prediction:.2f}")

        for factor_name in self.factor_names:
            if factor_name in factor_scores:
                score = factor_scores[factor_name]
                status = self._score_to_status(score)
                parts.append(f"{factor_name.capitalize()}: {status} ({score:.2f})")

        if component_grades:
            for comp_name in self.component_names:
                if comp_name in component_grades:
                    score = component_grades[comp_name]
                    status = self._score_to_status(score)
                    parts.append(f"{comp_name.capitalize()}: {status}")

        if confidences:
            low_conf = [m for m, c in confidences.items() if c < 0.5]
            if low_conf:
                parts.append(f"Note: Low confidence in {', '.join(low_conf)} modality")

        return " | ".join(parts)

    def _score_to_status(self, score: float) -> str:
        if score >= 0.9:
            return "excellent"
        elif score >= 0.7:
            return "good"
        elif score >= 0.5:
            return "fair"
        elif score >= 0.3:
            return "poor"
        else:
            return "critical"

    def explain_conflicts(
        self,
        conflict_scores: Dict[str, torch.Tensor],
        factor_scores: Dict[str, torch.Tensor],
        text_description: str
    ) -> Dict[str, Any]:
        explanations = []

        for modality, conflict_score in conflict_scores.items():
            conflict_val = conflict_score.item() if torch.is_tensor(conflict_score) else conflict_score

            if conflict_val > 0.3:
                explanations.append({
                    "modality": modality,
                    "conflict_score": conflict_val,
                    "severity": "high" if conflict_val > 0.6 else "medium",
                    "description": f"{modality.capitalize()} evidence conflicts with other modalities"
                })

        return {
            "has_conflicts": len(explanations) > 0,
            "conflict_explanations": explanations,
            "recommendation": "Review conflicting modalities manually" if explanations else "No conflicts detected"
        }

    def generate_structured_report(
        self,
        factor_scores: Dict[str, torch.Tensor],
        component_grades: Dict[str, torch.Tensor],
        price_prediction: float,
        ground_truth_price: Optional[float] = None
    ) -> Dict[str, Any]:
        report = {
            "prediction": {
                "estimated_price": round(price_prediction, 2),
                "ground_truth": round(ground_truth_price, 2) if ground_truth_price else None,
                "error": round(price_prediction - ground_truth_price, 2) if ground_truth_price else None
            },
            "factors": {},
            "components": {},
            "summary": ""
        }

        for factor_name, score in factor_scores.items():
            score_val = score.item() if torch.is_tensor(score) else score
            report["factors"][factor_name] = {
                "score": round(score_val, 3),
                "status": self._score_to_status(score_val),
                "impact": self._get_impact_description(score_val)
            }

        for comp_name, grade in component_grades.items():
            grade_val = grade.item() if torch.is_tensor(grade) else grade
            report["components"][comp_name] = {
                "grade": round(grade_val, 3),
                "status": self._score_to_status(grade_val)
            }

        good_factors = [f for f, v in report["factors"].items() if v["status"] in ["excellent", "good"]]
        bad_factors = [f for f, v in report["factors"].items() if v["status"] in ["poor", "critical"]]

        summary_parts = []
        if good_factors:
            summary_parts.append(f"Strengths: {', '.join(good_factors)}")
        if bad_factors:
            summary_parts.append(f"Concerns: {', '.join(bad_factors)}")
        report["summary"] = " | ".join(summary_parts)

        return report

    def _get_impact_description(self, score: float) -> str:
        if score >= 0.8:
            return "significantly_positive"
        elif score >= 0.6:
            return "positive"
        elif score >= 0.4:
            return "neutral"
        elif score >= 0.2:
            return "negative"
        else:
            return "significantly_negative"
