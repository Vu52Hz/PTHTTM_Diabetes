"""Shared Vietnamese normalization and topic matching for local and graph search."""

import re
import unicodedata


def normalize(text: str) -> str:
    raw = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    raw = "".join(c for c in raw if not unicodedata.combining(c))
    raw = re.sub("[^0-9a-z]+", " ", raw).strip()
    for pattern, replacement in (
        (r"\b(?:dtd|tieu duong|diabetes)\b", "dai thao duong"),
        (r"\b(?:typ|tuyp|loai|type) *([12])\b", r"type \1"),
        (r"\b(?:a1c|hb a1c)\b", "hba1c"),
        (r"\bdau hieu\b", "trieu chung"),
        (r"\bc peptide\b", "cpeptide"),
        (r"\b(?:peptid e? ?c|peptide c|c peptid)\b", "cpeptide"),
        (r"\b(?:mang bau|co bau|luc bau|khi bau|dang bau)\b", "mang thai"),
        (r"\b(?:tut duong|ha duong|duong bi tut)(?! huyet)\b", "ha duong huyet"),
        (r"\b(?:doi chan|hai chan)\b", "ban chan"),
        (r"\b(?:chat bot duong|chat duong bot|carbs?)\b", "carbohydrate"),
        (r"\b(?:rang mieng|nuou rang|rang nuou)\b", "rang loi"),
        (r"\b(?:nhin doi|de bung doi)\b", "nhin an"),
        (
            r"\b(?:duong huyet|glucose mau|luong duong) trung binh (?:trong |khoang )?(?:ba|3|2 3) thang\b",
            "hba1c",
        ),
        (r"\b(?:may|thiet bi|cam bien) (?:theo doi|do) (?:glucose|duong huyet) lien tuc\b", "cgm"),
        (r"\b(?:mat mo|nhin mo)\b", "mo mat"),
        (r"\b(?:tac hai|hau qua|anh huong den cac co quan|anh huong den nhung co quan)\b", "bien chung"),
        (r"\bduong (?:mau|huyet) (?:bi tut|xuong thap)\b", "ha duong huyet"),
        (r"\b(?:mot gen|1 gen)\b", "don gen"),
        (r"\b(?:nhan thuc pham|tren bao bi)\b", "nhan dinh duong"),
        (r"\b(?:duong huyet doi|duong huyet luc doi)\b", "glucose doi"),
        (r"\bduong mau\b", "duong huyet"),
    ):
        raw = re.sub(pattern, replacement, raw)
    return raw


ALIASES = {
    "trieuchung": ["dau hieu", "trieu chung", "khat nuoc", "tieu nhieu"],
    "nguyenhan": ["nguyen nhan", "vi sao bi"],
    "tukhangthe": ["khang the"],
    "nguyco": ["nguy co"],
    "brfss": ["brfss"],
    "hba1c": ["hba1c"],
    "cpeptide": ["cpeptide"],
    "ogtt": ["ogtt", "dung nap glucose", "glucose doi", "glucose luc doi"],
    "thaiky": ["thai ky", "mang thai", "thai phu", "thai nghen"],
    "dka": ["dka", "toan ceton", "toan keton"],
    "haduonghuyet": ["ha duong huyet", "tut duong huyet", "duong huyet thap"],
    "duonghuyet": ["duong huyet", "glucose"],
    "type1": ["type 1"],
    "type2": ["type 2"],
    "tientieuduong": ["tien dai thao duong"],
    "insulin": ["insulin"],
    "cgm": ["cgm", "do duong huyet lien tuc"],
    "bienchung": ["bien chung"],
    "banchan": ["ban chan", "loet chan"],
    "than": ["benh than", "ton thuong than", "suy than", "bien chung than"],
    "dinhduong": [
        "dinh duong",
        "bua an",
        "an cung gia dinh",
        "che do an",
        "an gi",
        "an uong",
        "tinh bot",
        "carbohydrate",
        "trai cay",
        "hoa qua",
        "thuc don",
        "khau phan",
        "an com",
        "dia an",
    ],
    "vandong": ["tap luyen", "van dong", "tap the duc", "di bo", "luyen tap", "the thao"],
    "mody": ["mody", "don gen"],
    "thankinh": ["than kinh", "te chan"],
    "rangmieng": ["rang mieng", "rang loi"],
    "phongngua": ["phong ngua", "phong tranh", "ngan ngua"],
    "phantype": ["phan type", "phan loai", "phan biet type"],
    "xetnghiem": ["xet nghiem nao", "cac xet nghiem"],
    "tinhthan": ["tinh than", "loi song", "giu thoi quen"],
    "xacnhan": [
        "xac nhan chan doan",
        "xac nhan xet nghiem",
        "xet nghiem bat thuong",
        "xet nghiem chan doan",
    ],
    "khainiem": ["khai niem", "dinh nghia"],
    "lichdo": ["lich do", "tan suat kiem tra", "khi nao can do"],
    "khigapom": ["bi om", "dang om", "cam cum"],
    "thuocla": ["thuoc la", "hut thuoc"],
    "buaangiadinh": [
        "thuc don cho ca nha",
        "thuc don phu hop gia dinh",
        "an cung gia dinh",
        "bua an gia dinh",
    ],
}


_CARE_REQUEST = re.compile(
    r"\b(?:luu y|chu y|de y|quan tam|(?:nen|can|phai) lam gi|"
    r"(?:tu )?cham soc(?: ban than| suc khoe)?|quan ly benh)\b"
)
_CARE_CONTEXT = set(
    "toi minh em con ba me bo nguoi nha benh nhan khi neu bi mac moi phat hien chan doan "
    "da duoc dang thi la co nen can phai lam gi nhung dieu nao nhat the nhu sao ra "
    "hang ngay thuong xuyen trong cuoc song sinh hoat cach van de cho xin hoi voi a khong vay".split()
)


def _asks_about_daily_care(normalized: str) -> bool:
    # A care request must stand on its own. Do not answer an unsupported question
    # about a particular food, procedure, etc. with generic diabetes advice.
    rest = re.sub(r"\bdai thao duong(?: type [12])?\b", " ", normalized)
    rest, count = _CARE_REQUEST.subn(" ", rest)
    return count > 0 and set(rest.split()) <= _CARE_CONTEXT


# Only match foods covered by the fruit guidance. After removing accents, words
# like "tao" and "cam" are ambiguous without an eating or fruit context.
_FRUIT = r"(?:tao|chuoi|cam|le|xoai|nho|dua hau|du du)"
_FRUIT_QUESTION = re.compile(
    rf"\b(?:an (?:duoc )?(?:(?:mot|nhieu|\d+) )?(?:(?:trai|qua) )?{_FRUIT}|"
    rf"{_FRUIT} (?:co (?:the )?|nen )?an|(?:trai|qua) {_FRUIT}|"
    rf"{_FRUIT} (?:thi sao|co duoc khong)|(?:trai cay|hoa qua) nguyen qua)\b"
)
_FRUIT_JUICE = re.compile(rf"\bnuoc ep (?:{_FRUIT}|trai cay|hoa qua)\b")
_NOT_FRESH_FRUIT = re.compile(
    r"\b(?:tao bon|tao tau|tao meo|tao do|giam tao|cam cum|say kho|mut trai cay)\b"
)


def topics(text: str) -> set[str]:
    padded = f" {normalize(text)} "
    found = {k for k, aliases in ALIASES.items() if any(f" {a} " in padded for a in aliases)}
    # In an eating question the type is context, not a request to classify diabetes.
    if found <= {"type1", "type2", "dinhduong", "duonghuyet"} and not _NOT_FRESH_FRUIT.search(padded):
        if _FRUIT_JUICE.search(padded) or (" nuoc ep " in padded and _FRUIT_QUESTION.search(padded)):
            return {"nuocep"}
        if _FRUIT_QUESTION.search(padded):
            return {"traicaytuoi"}
    if found & {"haduonghuyet", "cgm", "ogtt", "hba1c", "banchan", "tukhangthe", "cpeptide"}:
        found.discard("duonghuyet")
    if "xet nghiem" in padded and "xac nhan" in padded:
        found.add("xacnhan")
    if "khainiem" in found and len(found) > 1:
        found.discard("khainiem")
    if len(found) > 1:
        found.discard("xetnghiem")
    if " dai thao duong " in padded:
        if found <= {"type1", "type2"} and _asks_about_daily_care(padded):
            return {"chamsoc"}
        if not found:
            found.add("tongquan")
    return found


def in_scope(text: str) -> bool:
    s = normalize(text)
    if re.search(
        r"\b(dien thoai|bong da|chung khoan|lap trinh|thoi tiet|mua xe|bitcoin|banh mi lam the nao)\b", s
    ):
        return False
    subject = topics(s)
    if _FRUIT_QUESTION.search(s) or _FRUIT_JUICE.search(s):
        # General fruit guidance cannot establish individual contraindications.
        if _NOT_FRESH_FRUIT.search(s) or re.search(
            r"\b(di ung|soc phan ve|chong chi dinh|thuoc|kieng kali|loc mau|thai ky|mang thai)\b", s
        ):
            return False
    if (
        subject
        and subject <= {"khainiem", "khigapom", "lichdo", "thuocla", "buaangiadinh"}
        and not re.search(r"dai thao duong|insulin|glucose|duong huyet|bien chung", s)
    ):
        return False
    return bool(
        subject
        or re.search(
            r"\b(dai thao duong|tang duong|glucose|tuyen tuy|brfss|khang the|khang insulin|"
            r"tu mien|te bao beta|tieu nhieu|khat nuoc|duong doi|xet nghiem duong|metformin|diabetic)\b",
            s,
        )
    )
