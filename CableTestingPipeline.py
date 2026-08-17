import os
from IPython import display
display.clear_output()

from ultralytics import YOLO
from IPython.display import Image, display

from roboflow import Roboflow
from dotenv import load_dotenv

script_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = os.path.join(script_dir, 'API.txt')
load_dotenv(dotenv_path)
api_key = os.getenv("ROBOFLOW_API_KEY")

custom_model_path = "C:/Users/eehit/Desktop/RoboticsECSE/Research/AMP_MigrationVision/Cable_Detection/UpdatedRuns/segment/train/weights/best.pt"
#custom_model_path = "C:\\Users\\eehit\\Desktop\\RoboticsECSE\\Research\\AMP_MigrationVision\\runs\\segment\\train_5\\weights\\best.pt"
model = YOLO(custom_model_path)

results = model.predict(
    source="C:/Users/eehit/Desktop/RoboticsECSE/Research/AMP_MigrationVision/Cable_Detection/Images/IMG_8393.jpg", 
    conf=0.45, 
    show_boxes = False,
    save=False
    
)

custom_save_path = "C:/Users/eehit/Desktop/RoboticsECSE/Research/AMP_MigrationVision/Cable_Detection/Images/test_cable_segmented.jpg"
results[0].save(filename=custom_save_path)

Image(filename=custom_save_path)
