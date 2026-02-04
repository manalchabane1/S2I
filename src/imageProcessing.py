from PIL import Image
import matplotlib.pyplot as plt
import os
from sklearn.naive_bayes import GaussianNB
import numpy as np
import sklearn

#path = "/home/manal-chabane/Downloads/Init/Mer"
#dirs = os.listdir(path)
#dir = os.path.join(path, "resizedImages")
#os.makedirs(dir, exist_ok=True)

def resizeImage(img, h, l):
    #image = Image.open(i)
    #image = image.convert('RGB')
    resizedImage = img.resize((l,h), Image.Resampling.LANCZOS)
    #base_name = os.path.basename(i)
    #save_path = os.path.join(dir, base_name)
    #resizedImage.save(save_path, 'JPEG', quality = 90)
    return resizedImage




#path = "/home/manal-chabane/Downloads/Init/Mer/naqq.jpg"
#resizeImage(path, 256, 512)

def convert_image_to_jpeg_from_directory(directory_source,directory_dest):
    list_directory=["Mer","Ailleurs"]
    image_count=0
    for dir in list_directory:
        filepath_dir_source=os.path.join(directory_source,dir)
        filepath_dir_dest=os.path.join(directory_dest,dir)
        if not os.path.exists(filepath_dir_dest):
            os.makedirs(filepath_dir_dest)
        for file in os.listdir(filepath_dir_source):
            filename = os.fsdecode(file)
            with Image.open(os.path.join(filepath_dir_source,filename)) as img:
                rgb_im = img.convert('RGB')
                rgb_im=resizeImage(rgb_im, 256, 512)
                new_filename=f"{image_count}"+".jpeg"
                new_filepath=os.path.join(filepath_dir_dest,new_filename)
                rgb_im.save(new_filepath)
                image_count+=1


# directory_source=r"C:\Users\arnau\projetIA\Init"
# directory_dest=r"C:\Users\arnau\projetIA\ImgConvert"
# convert_image_to_jpeg_from_directory(directory_source,directory_dest)
directory_source=r"/home/manal-chabane/Documents/s2i_iaa/data"
directory_dest=r"/home/manal-chabane/Documents/s2i_iaa/data/imgConvert"
convert_image_to_jpeg_from_directory(directory_source,directory_dest)

def computeHisto(image_path):
    image = Image.open(image_path)
    image = image.convert('RGB')
    histogram = image.histogram()

    r_hist = histogram[0:256]
    g_hist = histogram[256:512]
    b_hist = histogram[512:768]

    plt.figure(figsize=(10, 6))
    plt.title("Color Histogram")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    
    plt.plot(r_hist, color='red', label='Red')
    plt.plot(g_hist, color='green', label='Green')
    plt.plot(b_hist, color='blue', label='Blue')
    
    plt.legend()
    plt.show()



def buildSampleFromPath(path1, path2):
    S = []

    for path, label in [(path1, +1), (path2, -1)]:
        for file in os.listdir(path):
            try:
                full_path = os.path.join(path, file)
                img = Image.open(full_path).convert("RGB")

                image_dict = {
                    "name_path": full_path,
                    "resized_image": img,
                    "X_histo": None,
                    "y_true_class": label,
                    "y_predicted_class": None
                }

                S.append(image_dict)
            except:
                pass

    return S

algolist=[
    {"name":sklearn.naive_bayes.GaussianNB,"hyper_param":{}},
    {"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":2, "algorithm":'ball_tree',"metric":'manhattan'}},
    {"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":4, "algorithm":'kd_tree',"metric":'euclidean'}},
    {"name":sklearn.svm.SVC,"hyper_param":{"C": 10, "kernel": "rbf","gamma": "scale","class_weight": "balanced","random_state": 42}}]

def fitFromHisto(S, algo):
    X= np.array([img['X_histo'] for img in S])
    y= np.array([img['y_true_class'] for img in S])
    model=algo['name'](**algo['hyper_param'])
    model.fit(X,y)
    print(f"Fit avec algo {algo['name']} terminé")
    return model


    def fitFromHisto(S, algo=None):
    X = np.array([img['X_histo'] for img in S])
    Y = np.array([img['y_true_class'] for img in S])

    model = GaussianNB()
    model.fit(X, Y)
    return model

def predictSingle(img_dict, model):
    histo = img_dict["X_histo"].reshape(1, -1)
    return model.predict(histo)[0]

def predictFromHisto(S, model):
    y_pred = []
    for img in S:
        pred = predictSingle(img, model)
        img["y_predicted_class"] = pred
        y_pred.append(pred)
    return np.array(y_pred)


