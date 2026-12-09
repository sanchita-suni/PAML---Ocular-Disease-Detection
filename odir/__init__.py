"""ODIR-5K dual-eye classification, v2. Author: Sanchita Sunil."""

CLASSES = ["N", "D", "G", "C", "A", "H", "M", "O"]
NUM_CLASSES = len(CLASSES)
CLASS_NAMES = {
    "N": "Normal",
    "D": "Diabetic retinopathy",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "Age-related macular degeneration",
    "H": "Hypertensive retinopathy",
    "M": "Pathological myopia",
    "O": "Other diseases / abnormalities",
}
