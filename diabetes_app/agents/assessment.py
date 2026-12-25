from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from typing import Any

from .. import config
from ..config import MODEL_FEATURES
from ..prediction.model_service import (
    load_metadata,
    nhanes_features,
    predict_health_category,
    predict_nhanes,
)


class PatientDataAgent:
    """Validate both the training schema and clinical context before inference."""

    binary_fields = {
        "HighBP",
        "HighChol",
        "CholCheck",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "DiffWalk",
        "Sex",
    }

    def intake(self, features, clinical, info, family):
        from pydantic import ValidationError

        from .contracts import AssessmentRequest

        try:
            request = AssessmentRequest(
                features=features, clinical=clinical, type_info=info, family=family
            )
        except ValidationError as exc:
            return [
                "Dữ liệu không hợp lệ, kiểm tra giá trị và đơn vị của " + ".".join(map(str, e["loc"]))
                for e in exc.errors()
            ]
        errors = self.validate(request.features)
        if set(features) - set(MODEL_FEATURES):
            errors.append("Có biến ngoài danh sách cho phép.")
        h = request.type_info
        if h.pregnant is not None and h.pregnant != request.clinical.pregnant:
            errors.append("Thông tin thai kỳ không nhất quán.")
        if h.age_years is not None:
            if h.age_at_diagnosis is not None and h.age_at_diagnosis > h.age_years:
                errors.append("Tuổi chẩn đoán không thể lớn hơn tuổi hiện tại.")
            if features.get("Age") != min(13, 1 if h.age_years < 25 else 2 + (h.age_years - 25) // 5):
                errors.append("Tuổi hiện tại không khớp nhóm tuổi.")
        if h.request_type_model and "HighChol" not in features:
            errors.append("NHIS yêu cầu thông tin cholesterol.")
        if h.request_nhanes_model and not {"Sex", "BMI", "Smoker", "HighBP", "Age"} <= features.keys():
            errors.append("NHANES cần nhóm tuổi, giới tính, BMI, hút thuốc và tăng huyết áp.")
        return errors

    def validate(self, features: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        try:
            required = load_metadata()["feature_columns"]
        except (ValueError, KeyError, OSError):
            required = MODEL_FEATURES
        missing = [name for name in required if name not in features or features[name] is None]
        if missing:
            errors.append("Thiếu trường mô hình: " + ", ".join(missing))
            return errors
        for name in set(required) | (features.keys() & set(MODEL_FEATURES)):
            try:
                value = float(features[name])
            except (TypeError, ValueError):
                errors.append(f"{name} phải là số.")
                continue
            if not math.isfinite(value):
                errors.append(f"{name} phải hữu hạn.")
            elif name in self.binary_fields and value not in (0.0, 1.0):
                errors.append(f"{name} chỉ nhận 0 hoặc 1.")
            elif name == "BMI" and not 10 <= value <= 100:
                errors.append("BMI cần nằm trong khoảng 10–100 để khớp miền dữ liệu mẫu.")
            elif name == "Age" and value not in range(1, 14):
                errors.append("Age trong dataset là mã nhóm từ 1 đến 13, không phải tuổi trực tiếp.")
            elif name == "Education" and value not in range(1, 7):
                errors.append("Education trong dataset là mã từ 1 đến 6.")
            elif name == "Income" and value not in range(1, 9):
                errors.append("Income trong dataset là mã từ 1 đến 8.")
            elif name == "GenHlth" and value not in range(1, 6):
                errors.append("GenHlth trong dataset là mã từ 1 đến 5.")
            elif name in {"MentHlth", "PhysHlth"} and value not in range(0, 31):
                errors.append(f"{name} là số ngày trong khoảng 0–30.")
        return errors


class DiabetesPredictionAgent:
    """Thin wrapper around the separately trained model artifact."""

    def predict(self, features: dict[str, Any], family="ml") -> dict[str, Any]:
        return predict_health_category(features, family=family)


class NhanesAgent:
    """Research only. A measured HbA1c takes precedence over a projected class."""

    @staticmethod
    def prepare(features, clinical, info):
        try:
            return nhanes_features(features, clinical, info), None
        except ValueError as exc:
            return None, str(exc)

    @staticmethod
    def predict(row, family):
        return predict_nhanes(row, family)


class RuleBasedAgent:
    """Separate missing data, unsuitable context, and actionable rule matches."""

    limits = {
        "a1c_percent": ("HbA1c", 30, 5.7, 6.5),
        "fasting_glucose_mg_dl": ("Đường huyết đói", 1000, 100, 126),
        "ogtt_2h_mg_dl": ("OGTT 2 giờ", 1000, 140, 200),
        "random_glucose_mg_dl": ("Đường huyết bất kỳ", 1000, None, 200),
    }

    def evaluate(self, clinical):
        clinical = clinical or {}
        present = [k for k in self.limits if clinical.get(k) is not None]

        def result(status, *messages):
            return {"status": status, "flags": list(messages), "fields": present}

        if not present:
            return result(
                "missing", "Chưa nhập HbA1c hoặc đường huyết. Điểm mô hình không thay thế xét nghiệm."
            )
        if clinical.get("pregnant") is not False:
            context = (
                "Đang mang thai" if clinical.get("pregnant") is True else "Chưa rõ tình trạng mang thai"
            )
            return result(
                "deferred",
                context + ". Tạm dừng diễn giải ngưỡng. Hãy hỏi nhân viên y tế về xét nghiệm phù hợp.",
            )
        flags, warning, errors = [], False, False
        for key in present:
            title, cap, lower, upper = self.limits[key]
            try:
                value = float(clinical[key])
            except (ValueError, TypeError):
                value = float("nan")
            if not 0 < value <= cap:
                errors = True
                flags.append(f"{title} ngoài miền nhập liệu. Kiểm tra lại số và đơn vị.")
            elif lower is None:
                if value >= upper and clinical.get("classic_hyperglycemia_symptoms") is True:
                    warning = True
                    flags.append(
                        f"{title} kèm triệu chứng đã khai cần được nhân viên y tế đánh giá sớm."
                    )
                else:
                    flags.append(f"{title} riêng lẻ chưa đủ để diễn giải theo quy tắc này.")
            elif value >= upper:
                warning = True
                flags.append(
                    f"{title} nằm trong ngưỡng xét nghiệm đái tháo đường thường dùng. Cần bác sĩ xác nhận."
                )
            elif value >= lower:
                warning = True
                flags.append(
                    f"{title} nằm trong khoảng tiền tiểu đường thường dùng. Cần trao đổi với bác sĩ."
                )
            else:
                flags.append(
                    f"Đã nhận {title}. Chưa chạm ngưỡng cảnh báo của quy tắc này. Chưa thể loại trừ bệnh."
                )
        return result("flagged" if warning else "invalid" if errors else "received", *flags)

    def assess(self, clinical):
        return self.evaluate(clinical)["flags"]


class TypeAnalysisAgent:
    """Rule-based discussion of type clues; this is not a trained type classifier."""

    def analyze(self, patient: dict[str, Any] | None) -> dict[str, Any]:
        patient = patient or {}
        known_type = patient.get("known_diabetes_type", "Chưa rõ")
        if known_type and known_type != "Chưa rõ":
            return {
                "status": "Người dùng khai báo đã được chẩn đoán",
                "candidates": [known_type],
                "signals": ["Đây là thông tin do người dùng khai báo, chưa được hệ thống xác minh."],
                "limitations": "BRFSS không có nhãn type 1/type 2; cần dùng hồ sơ và đánh giá của nhân viên y tế.",
            }

        t1: list[str] = []
        t2: list[str] = []
        other: list[str] = []
        pregnancy = patient.get("pregnant") is True
        diagnosed_during_pregnancy = patient.get("diagnosed_during_pregnancy") is True
        gestational = []
        if pregnancy and diagnosed_during_pregnancy:
            gestational.append(
                "Người dùng cho biết phát hiện tăng đường huyết trong thai kỳ; cần đánh giá theo quy trình tiểu đường thai kỳ."
            )

        autoantibodies = patient.get("autoantibodies", "Chưa xét nghiệm")
        if autoantibodies == "Dương tính":
            t1.append(
                "Người dùng khai báo tự kháng thể đảo tụy dương tính; đây là dữ kiện cần bác sĩ diễn giải."
            )
        if patient.get("c_peptide_status") == "Thấp theo bác sĩ":
            t1.append(
                "Người dùng khai báo C-peptide thấp theo bác sĩ; cần diễn giải cùng glucose, điều trị và diễn biến bệnh."
            )
        age = patient.get("age_at_diagnosis")
        if age is not None and float(age) < 35:
            t1.append(
                "Tuổi lúc chẩn đoán dưới 35 là một dấu hiệu có thể khiến bác sĩ xem xét type 1, nhưng không đủ để kết luận."
            )
        bmi = patient.get("bmi_at_diagnosis")
        if bmi is not None and float(bmi) < 25:
            t1.append(
                "BMI dưới 25 tại thời điểm chẩn đoán là một đặc điểm có thể liên quan type 1; không xác nhận type."
            )
        if patient.get("unintentional_weight_loss") is True:
            t1.append("Sụt cân không chủ ý là dấu hiệu cần đưa vào đánh giá lâm sàng.")
        if patient.get("ketoacidosis") is True:
            t1.append(
                "Tiền sử nhiễm toan ceton là dấu hiệu cần bác sĩ đánh giá khẩn/cẩn trọng; không tự kết luận type."
            )
        if patient.get("very_high_glucose") is True:
            t1.append(
                "Người dùng khai báo đường huyết rất cao lúc khởi phát; cần đối chiếu kết quả xét nghiệm và diễn biến bệnh."
            )

        if bmi is not None and float(bmi) >= 25:
            t2.append(
                "BMI từ 25 trở lên tại thời điểm chẩn đoán có thể là một đặc điểm liên quan type 2, nhưng không đủ để phân loại."
            )
        if patient.get("unintentional_weight_loss") is False:
            t2.append(
                "Không có sụt cân không chủ ý là một đặc điểm có thể gặp ở type 2; không xác nhận type."
            )
        if patient.get("ketoacidosis") is False:
            t2.append(
                "Không có nhiễm toan ceton là một đặc điểm có thể gặp ở type 2; không xác nhận type."
            )
        if patient.get("family_diabetes_multiple_generations") is True:
            other.append(
                "Tiền sử tiểu đường qua nhiều thế hệ là thông tin nên trao đổi với bác sĩ về các type đặc hiệu, bao gồm type đơn gen khi phù hợp."
            )
        if patient.get("pancreatic_disease_or_related_medicine") is True:
            other.append(
                "Bệnh tụy hoặc thuốc liên quan là thông tin cần đưa cho nhân viên y tế để xem xét type đặc hiệu do nguyên nhân khác."
            )

        candidates: list[str] = []
        if len(t1) >= 2 or autoantibodies == "Dương tính":
            candidates.append("Có dấu hiệu cần bác sĩ xem xét type 1")
        if len(t2) >= 2:
            candidates.append("Có một số đặc điểm có thể gặp ở type 2")
        if pregnancy and diagnosed_during_pregnancy:
            candidates.append("Cần đánh giá tiểu đường thai kỳ")
        if other:
            candidates.append("Cần xem xét type đặc hiệu khác nếu bác sĩ thấy phù hợp")
        if not candidates:
            candidates.append("Chưa đủ dữ kiện để phân tích type")

        return {
            "status": "Phân tích dấu hiệu để thảo luận, không phải phân loại/chẩn đoán",
            "candidates": candidates,
            "signals": t1 + t2 + gestational + other
            or ["Chưa có xét nghiệm/đặc điểm type đủ để nêu hướng cụ thể."],
            "limitations": (
                "Các dấu hiệu type 1/type 2 có thể chồng lấp. Cần bác sĩ xem xét diễn biến, xét nghiệm tự kháng thể, "
                "C-peptide hoặc xét nghiệm di truyền tùy trường hợp. BRFSS chỉ có nhãn khảo sát 0/1/2, không có nhãn type 1/type 2."
            ),
        }


class MonitoringAgent:
    """Write a minimal trace without recording patient features or chat text."""

    def record(self, request_id: str, events: list[dict[str, str]]) -> None:
        entry = {
            "request_id": request_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "events": events,
            "workflow_version": "gc-v3",
            "processing_ms": round(sum(e.get("execution_time_ms", 0) for e in events), 2),
        }
        try:
            config.AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with config.AUDIT_LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            logging.warning("Không ghi được nhật ký Agent.")


class CounselingAgent:
    """Suggests safe, general next steps without prescribing treatment."""

    def advise(
        self,
        prediction: dict[str, Any] | None,
        rule_flags: list[str],
        type_result: dict[str, Any],
        evidence: list[dict[str, Any]],
    ) -> list[str]:
        advice: list[str] = []
        if prediction and prediction.get("predicted_class", 0) in (1, 2):
            advice.append(
                "Model đánh dấu nhãn khảo sát tiền tiểu đường/tiểu đường; hãy xem kết quả cùng nhân viên y tế và hỏi xem có cần xét nghiệm lâm sàng xác nhận hay không."
            )
        elif prediction:
            advice.append(
                "Model chọn nhãn khảo sát không tiểu đường, nhưng điểm này không loại trừ bệnh. Nếu có triệu chứng hoặc lo ngại, hãy trao đổi với nhân viên y tế về xét nghiệm phù hợp."
            )
        if any(
            "nằm trong ngưỡng xét nghiệm" in flag or "nằm trong khoảng tiền tiểu đường" in flag
            for flag in rule_flags
        ):
            advice.append(
                "Mang kết quả xét nghiệm đã có tới buổi khám; nhân viên y tế sẽ xem xét xác nhận và bối cảnh cá nhân."
            )
        candidates = type_result.get("candidates", [])
        if any("xem xét" in item or "đánh giá" in item or "type 2" in item for item in candidates):
            advice.append(
                "Để phân type, hãy chia sẻ diễn biến bệnh và các kết quả đã có; hỏi nhân viên y tế xem có cần xét nghiệm bổ sung không."
            )
        advice.append("Không tự bắt đầu, ngừng hoặc đổi thuốc dựa trên chatbot hay điểm model.")
        return advice
