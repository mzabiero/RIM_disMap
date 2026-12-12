import matplotlib.pyplot as plt


class GUI:
    def __init__(self, layout=(1, 2)):
        rows, cols = layout
        self.fig, self.axes = plt.subplots(rows, cols, squeeze=False)

    def show_image(self, img, row, col, title=""):
        ax = self.axes[row, col]
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    def show(self):
        self.fig.tight_layout()
        plt.show()

