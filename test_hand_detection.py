import cv2
from preprocessing.hand_detector import detect_hand_region

img_path = "dataset/mudra/tripathaka/" + __import__("os").listdir("dataset/mudra/tripathaka")[0]

image = cv2.imread(img_path)
hand_crop = detect_hand_region(image)

cv2.imshow("Original", image)
cv2.imshow("Detected Hand", hand_crop)
cv2.waitKey(0)
cv2.destroyAllWindows()