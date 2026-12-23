import os
import time
from PIL import Image


def wait_for_path(path, check_interval=1, timeout=600):
    start_time = time.time()
    while not os.path.exists(path):
        elapsed_time = time.time() - start_time
        if elapsed_time >= timeout:
            print(f"Timeout reached: {timeout} seconds. Path does not exist: {path}")
            return False
        print(f"Path does not exist: {path}. Checking again in {check_interval} seconds...")
        time.sleep(check_interval)
    return True


def pil_loader(path):
    wait_for_path(path)

    img = None
    is_ok = False
    while not is_ok:
        try:
            img = Image.open(path).convert('RGB')
            is_ok = True
        except:
            time.sleep(1)
            continue
    return img


def pil_loader_1(path):
    wait_for_path(path)

    img = None
    is_ok = False
    while not is_ok:
        try:
            img = Image.open(path).convert('1')
            is_ok = True
        except:
            time.sleep(1)
            continue
    return img


def pil_loader_L(path):
    wait_for_path(path)

    img = None
    is_ok = False
    while not is_ok:
        try:
            img = Image.open(path).convert('L')
            is_ok = True
        except:
            time.sleep(1)
            continue
    return img


def get_img_loader(loader_type):
    if loader_type == 'pil':
        return pil_loader
    elif loader_type == 'pil_1':
        return pil_loader_1
    elif loader_type == 'pil_L':
        return pil_loader_L
    # elif loader_type == 'accimage':
    #     torchvision.set_image_backend('accimage')
    #     return accimage_loader
    else:
        raise ValueError('invalid image loader type: {}'.format(loader_type))
