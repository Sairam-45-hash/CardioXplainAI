from typing import Dict, List, Optional

AAMI_MAP: Dict[str, str] = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q", "?": "Q", "P": "Q", "x": "Q", "|": "Q", "~": "Q", "+": "Q",
}

DIAGNOSTIC_MAP: Dict[str, str] = {
    "N": "Normal", "e": "Normal", "j": "Normal",
    "L": "LBBB",
    "R": "RBBB",
    "V": "PVC", "E": "PVC",
    "A": "Others", "a": "Others", "J": "Others", "S": "Others", "F": "Others",
    "/": "Others", "f": "Others", "Q": "Others", "?": "Others", "P": "Others", "x": "Others", "|": "Others", "~": "Others", "+": "Others",
}

CLASS_NAMES = {
    "aami": ["N", "S", "V", "F", "Q"],
    "diagnostic": ["Normal", "LBBB", "RBBB", "PVC", "Others"],
}


def get_class_names(mode: str = "aami") -> List[str]:
    mode = mode.lower()
    if mode not in CLASS_NAMES:
        raise ValueError(f"Unknown label mode: {mode}. Use one of {list(CLASS_NAMES)}")
    return CLASS_NAMES[mode]


def map_label(symbol: str, mode: str = "aami") -> Optional[str]:
    mode = mode.lower()
    mapping = AAMI_MAP if mode == "aami" else DIAGNOSTIC_MAP
    return mapping.get(symbol)


def label_to_index(label: str, mode: str = "aami") -> int:
    return get_class_names(mode).index(label)


def index_to_label(index: int, mode: str = "aami") -> str:
    return get_class_names(mode)[int(index)]
