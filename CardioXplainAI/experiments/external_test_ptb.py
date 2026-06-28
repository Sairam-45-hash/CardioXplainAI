"""PTB external validation template.

PTB contains diagnostic-record labels and 12-lead ECG. Map record-level diagnoses to the selected label space,
resample to 360 Hz, extract R-peak-centered beats, and call src.evaluate.evaluate_arrays.
"""
print("PTB external-validation loader is dataset-specific; use the MIT-BIH preprocessing pattern in src.dataset.")
