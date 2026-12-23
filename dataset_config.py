CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "healthy",
    "mel", "nv", "vasc", "vitiligo"
]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_DISPLAY_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "healthy": "Healthy Skin",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion",
    "vitiligo": "Vitiligo"
}

CLASS_DESCRIPTIONS = {
    "akiec": "Precancerous skin lesion caused by chronic sun exposure, which can develop into squamous cell carcinoma.",
    "bcc": "A common type of skin cancer that begins in the basal cells, typically appearing as a transparent bump on the skin.",
    "bkl": "A non-cancerous skin growth that can appear in various colors, ranging from light tan to black.",
    "df": "A benign, slow-growing skin nodule typically found on the lower legs.",
    "healthy": "Normal, healthy skin without signs of significant lesions or diseases.",
    "mel": "The most serious type of skin cancer, develops in the cells (melanocytes) that produce melanin.",
    "nv": "A common benign skin lesion often called a mole, formed by a cluster of melanocytes.",
    "vasc": "A condition involving abnormalities in blood vessels of the skin, such as cherry angiomas.",
    "vitiligo": "An autoimmune disorder causing loss of skin color in blotches due to pigment cell destruction."
}

CLASS_SYMPTOMS = {
    "akiec": "Rough, scaly patches on sun-exposed skin, sometimes itchy or burning.",
    "bcc": "Pearly or waxy bump, flat scar-like lesion, or a bleeding/scabbing sore that heals and returns.",
    "bkl": "Waxy, scaly, slightly elevated appearance, often looking pasted onto the skin.",
    "df": "Firm, small bump (pink, red, or brown) that feels like a hard lump under the skin.",
    "healthy": "None.",
    "mel": "New unusual growth or change in existing mole (ABCDE: Asymmetry, Border, Color, Diameter, Evolving).",
    "nv": "Uniform in color (brown, black, or tan), round or oval, usually small.",
    "vasc": "Red, purple, or blue marks on the skin, sometimes elevated.",
    "vitiligo": "Patchy loss of skin color, premature whitening of hair on affected areas."
}

CLASS_PRECAUTIONS = {
    "akiec": "Strict sun protection and regular dermatological check-ups.",
    "bcc": "Avoid UV exposure, use broad-spectrum sunscreen, and seek prompt medical evaluation.",
    "bkl": "Generally harmless; sun protection recommended and monitor for irritation.",
    "df": "Typically harmless; monitor for sudden size or color changes.",
    "healthy": "Maintain routine sun protection and daily moisturizing.",
    "mel": "Immediate dermatological evaluation and strict sun avoidance.",
    "nv": "Monitor regularly using the ABCDE rule and protect from excessive sun.",
    "vasc": "Avoid scratching to prevent bleeding; consult a doctor if it changes rapidly.",
    "vitiligo": "Protect depigmented areas with high SPF sunscreen."
}

CLASS_RISK_LEVEL = {
    "akiec": "moderate",
    "bcc": "high",
    "bkl": "low",
    "df": "low",
    "healthy": "none",
    "mel": "high",
    "nv": "low",
    "vasc": "low",
    "vitiligo": "low"
}

CLASS_CATEGORY = {
    "akiec": "malignant_neoplasm",
    "bcc": "malignant_neoplasm",
    "bkl": "benign_neoplasm",
    "df": "benign_neoplasm",
    "healthy": "healthy",
    "mel": "malignant_neoplasm",
    "nv": "benign_neoplasm",
    "vasc": "vascular",
    "vitiligo": "pigmentation_disorder"
}

CATEGORY_DISPLAY_NAMES = {
    "malignant_neoplasm": "Malignant Neoplasms",
    "benign_neoplasm": "Benign Neoplasms",
    "vascular": "Vascular Conditions",
    "pigmentation_disorder": "Pigmentation Disorders",
    "healthy": "Healthy Skin"
}

STATUS_HEALTHY = "healthy"
STATUS_DISEASE = "disease"
STATUS_NON_DISEASE = "non_disease_condition"
STATUS_INVALID = "invalid_input"
STATUS_LOW_QUALITY = "low_quality"
STATUS_UNCERTAIN = "uncertain"

HEALTHY_CLASSES = {"healthy"}
DISEASE_CLASSES = set(CLASS_NAMES) - HEALTHY_CLASSES


def get_disease_info(class_name):
    if class_name not in CLASS_NAMES:
        return {}
    return {
        "id": class_name,
        "name": CLASS_DISPLAY_NAMES.get(class_name, class_name),
        "description": CLASS_DESCRIPTIONS.get(class_name, ""),
        "symptoms": CLASS_SYMPTOMS.get(class_name, ""),
        "precautions": CLASS_PRECAUTIONS.get(class_name, ""),
        "risk_level": CLASS_RISK_LEVEL.get(class_name, "unknown"),
        "category": CATEGORY_DISPLAY_NAMES.get(CLASS_CATEGORY.get(class_name, ""), "Unknown")
    }


def get_risk_percentage(class_name, confidence):
    if confidence <= 1.0:
        confidence = confidence * 100
    if class_name == "healthy":
        return 0.0
    risk_level = CLASS_RISK_LEVEL.get(class_name, "low")
    if risk_level == "high":
        return min(70.0 + (confidence * 0.25), 95.0)
    elif risk_level == "moderate":
        return min(45.0 + (confidence * 0.20), 65.0)
    else:
        return min(30.0 + (confidence * 0.05), 35.0)
