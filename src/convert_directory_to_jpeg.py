from PIL import Image
import os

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
                new_filename=f"{image_count}"+".jpeg"
                new_filepath=os.path.join(filepath_dir_dest,new_filename)
                rgb_im.save(new_filepath)
                image_count+=1


directory_source=r"C:\Users\arnau\projetIA\Init"
directory_dest=r"C:\Users\arnau\projetIA\ImgConvert"
convert_image_to_jpeg_from_directory(directory_source,directory_dest)
