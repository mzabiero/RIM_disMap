import os
import cv2

class imgIO:
    def __init__(self, inPaths, outPath):
        self.inPaths = inPaths
        self.outPath = outPath
    def load_raw_images(self):
        # Load images from the input path
        
        imgL = cv2.cvtColor(cv2.imread(self.inPaths[0]), cv2.COLOR_BGR2RGB)
        imgR = cv2.cvtColor(cv2.imread(self.inPaths[1]), cv2.COLOR_BGR2RGB)

        print(f"Loaded images: {self.inPaths[0]} and {self.inPaths[1]}")
        return imgL, imgR
    
    def save_image(self, img, filename):
        # Save the image to the output path
        if not os.path.exists(self.outPath):
            os.makedirs(self.outPath)
        cv2.imwrite(os.path.join(self.outPath, filename), img)
        print(f"Saved image: {self.outPath, filename}")