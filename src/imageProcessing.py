from PIL import Image
import os


path = "/home/manal-chabane/Downloads/Init/Mer"
dirs = os.listdir(path)
dir = os.path.join(path, "resizedImages")
os.makedirs(dir, exist_ok=True)

def resizeImage(i, h, l):
    image = Image.open(i)
    image = image.convert('RGB')
    resizedImage = image.resize((l,h), Image.Resampling.LANCZOS)
    base_name = os.path.basename(i)
    save_path = os.path.join(dir, base_name)
    resizedImage.save(save_path, 'JPEG', quality = 90)
    return resizedImage




path = "/home/manal-chabane/Downloads/Init/Mer/naqq.jpg"
resizeImage(path, 256, 512)