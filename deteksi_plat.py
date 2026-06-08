import cv2
import matplotlib.pyplot as plt

def detect_plate_number(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return "Gambar tidak ditemukan"

    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    plate_contour = None

    for contour in contours:
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) == 4:
            plate_contour = approx
            break

    if plate_contour is not None:

        x, y, w, h = cv2.boundingRect(plate_contour)

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Plat Nomor Terdeteksi")
        plt.axis('off')
        plt.show()

        return "Plat nomor terdeteksi"

    else:
        return "Plat nomor tidak terdeteksi"


image_path = "car.jpg"

hasil = detect_plate_number(image_path)

print(hasil)