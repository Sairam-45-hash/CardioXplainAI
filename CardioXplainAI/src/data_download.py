from pathlib import Path
from typing import List, Optional
import wfdb

MITBIH_RECORDS = [
    "100","101","102","103","104","105","106","107","108","109",
    "111","112","113","114","115","116","117","118","119","121",
    "122","123","124","200","201","202","203","205","207","208",
    "209","210","212","213","214","215","217","219","220","221",
    "222","223","228","230","231","232","233","234"
]


def download_mitbih(data_dir: str = "data/raw/mitdb", records: Optional[List[str]] = None) -> None:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", dl_dir=data_dir, records=records or MITBIH_RECORDS)


def get_available_records(data_dir: str = "data/raw/mitdb") -> List[str]:
    paths = sorted(Path(data_dir).glob("*.hea"))
    return [p.stem for p in paths]


def load_record(data_dir: str, record_id: str):
    return wfdb.rdrecord(str(Path(data_dir) / record_id))


def load_annotation(data_dir: str, record_id: str, annotator: str = "atr"):
    return wfdb.rdann(str(Path(data_dir) / record_id), annotator)


def select_channel(record, preferred: str = "MLII") -> int:
    names = [n.strip() for n in record.sig_name]
    if preferred in names:
        return names.index(preferred)
    for candidate in ["MLII", "II", "V1", "V5"]:
        if candidate in names:
            return names.index(candidate)
    return 0
