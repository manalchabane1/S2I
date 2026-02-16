from PIL import Image
import matplotlib.pyplot as plt
import os
from sklearn.naive_bayes import GaussianNB
import numpy as np


def resizeImage(img, h, l):
    return img.resize((l,h), Image.Resampling.LANCZOS)



# def convert_image_to_jpeg_from_directory(directory_source,directory_dest):
#     list_directory=["Mer","Ailleurs"]
#     image_count=0
#     for dir in list_directory:
#         filepath_dir_source=os.path.join(directory_source,dir)
#         filepath_dir_dest=os.path.join(directory_dest,dir)
#         if not os.path.exists(filepath_dir_dest):
#             os.makedirs(filepath_dir_dest)
#         for file in os.listdir(filepath_dir_source):
#             filename = os.fsdecode(file)
#             with Image.open(os.path.join(filepath_dir_source,filename)) as img:
#                 rgb_im = img.convert('RGB')
#                 rgb_im=resizeImage(rgb_im, 256, 512)
#                 new_filename=f"{image_count}"+".jpeg"
#                 new_filepath=os.path.join(filepath_dir_dest,new_filename)
#                 rgb_im.save(new_filepath)
#                 image_count+=1


def computeHisto(img):
    img = img.convert('RGB')
    histogram = img.histogram()
    return np.array(histogram, dtype=np.float64)

    # r_hist = histogram[0:256]
    # g_hist = histogram[256:512]
    # b_hist = histogram[512:768]

    # plt.figure(figsize=(10, 6))
    # plt.title("Color Histogram")
    # plt.xlabel("Pixel Value")
    # plt.ylabel("Frequency")
    
    # plt.plot(r_hist, color='red', label='Red')
    # plt.plot(g_hist, color='green', label='Green')
    # plt.plot(b_hist, color='blue', label='Blue')
    
    # plt.legend()
    # plt.show()



def buildSampleFromPath(root_path, split):
    S = []
    classes = [("Mer", +1), ("Ailleurs", -1)]

    for folder_name, label in classes:
        folder_path = os.path.join(root_path, split, folder_name)
        
        for file in os.listdir(folder_path):
            full_path = os.path.join(folder_path, file)
            
            try:
                img = Image.open(full_path).convert("RGB")
                img = resizeImage(img, 256, 512)
                
                image_dict = {
                    "name_path": full_path,
                    "resized_image": img,
                    "X_histo": computeHisto(img),
                    "y_true_class": label,
                    "y_predicted_class": None
                }

                S.append(image_dict)
            
            except:
                pass

    return S

def getXY (S):
    x = np.array ([img["X_histo"] for img in S])
    y = np.array([img["y_true_class"] for img in S])
    return x, y
