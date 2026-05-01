#visualize
import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_matrix(cm, save_path="outputs/confusion_matrix.png"):
    """
    Plot and display confusion matrix
    """
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    # Save image
    plt.savefig(save_path)

    # SHOW POP-UP WINDOW
    plt.show()

    # Close figure after showing
    plt.close()