import os
from argparse import ArgumentParser
import sys

import image_io
import imgPreproc
def main(argv=None):
    # FLAGS
    IS_GUI = True
    if IS_GUI:
        import matplotlib.pyplot as plt
        from gui import GUI
        gui = GUI((2, 3))

    # INIT
    parser = ArgumentParser()
    parser.add_argument("--left_img", help="Path to the left image")
    parser.add_argument("--right_img", help="Path to the right image")
    parser.add_argument("--out_path", help="Path to the output directory")
    args = parser.parse_args(argv)

    
    # LOADING IN 
    print("Starting disparity map generation")
    projRoot = os.path.dirname(os.path.abspath(__file__))
    imgLPath, imgRPath, outPath = os.path.join(projRoot, args.left_img), os.path.join(projRoot, args.right_img), os.path.join(projRoot, args.out_path)

    imgL, imgR = image_io.IO([imgLPath, imgRPath], outPath).load_raw_images()
    print(f"Loaded images: {args.left_img} and {args.right_img}")
    if IS_GUI:
        gui.show_image(imgL, row=0, col=0, title="Left")
        gui.show_image(imgR, row=1, col=0, title="Right")

    # PREPROCESSING
    imgL_gray, imgR_gray = imgPreproc.preprocImgs(imgL, imgR)
    if IS_GUI:
            gui.show_image(imgL_gray, row=0, col=1, title="Left")
            gui.show_image(imgR_gray, row=1, col=1, title="Right")
            gui.show()
    # PROCESSING

    # SAVING 
    image_io.IO([imgLPath, imgRPath], outPath).save_image(imgL, "left_image.png")
    image_io.IO([imgLPath, imgRPath], outPath).save_image(imgR, "right_image.png")
    print("Disparity map generation completed")



if __name__  == "__main__":
    sys.exit(main())
