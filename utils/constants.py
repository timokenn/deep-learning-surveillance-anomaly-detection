"""Project-wide constants. Every module imports the class list from here."""

# The single class list used in every module. These are called "anomaly classes".
ANOMALY_CLASSES = ["Shoplifting", "Shooting"]
NORMAL_LABEL = "Normal"
ALL_VIDEO_CLASSES = [NORMAL_LABEL] + ANOMALY_CLASSES

CLASS_TO_IDX = {c: i for i, c in enumerate(ANOMALY_CLASSES)}

# State names emitted by the staged detector (System C).
STATE_NORMAL = "Normal"
STATE_SUSPICION = "Early Suspicion"
STATE_UNCERTAIN = "Uncertain Anomaly"
STATE_CONFIRMED_PREFIX = "Confirmed: "

KAGGLE_DATASET = "minmints/ufc-crime-full-dataset"

DATASET_CITATION = (
    'W. Sultani, C. Chen and M. Shah, "Real-world Anomaly Detection in Surveillance Videos," '
    "in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 6479-6488."
)

SCORE_DISCLAIMER = (
    "Scores are model outputs, not calibrated probabilities, and are not legal judgments."
)
