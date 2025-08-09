from deepface import DeepFace
import cv2

# Path to your known image of Rolando
rolando_image = "/Users/mayur/Downloads/WhatsApp Image 2568-07-27 at 14.59.05.jpeg"

# Path to the image you want to test
test_image = "/Users/mayur/Downloads/WhatsApp Image 2568-07-27 at 14.59.05.jpeg"

# Compare using DeepFace
result = DeepFace.verify(img1_path=rolando_image, img2_path=test_image, model_name="Facenet")

if result["verified"]:
    print("✅ This is Mayur!")
else:
    print("❌ This is NOT Mayur.")
