import cv2

def preprocImgs(imgL, imgR):
    # Convert images to grayscale
    imgL_gray = cv2.cvtColor(imgL, cv2.COLOR_RGB2GRAY)
    imgR_gray = cv2.cvtColor(imgR, cv2.COLOR_RGB2GRAY)
    
    return imgL_gray, imgR_gray