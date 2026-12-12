import sys
import numpy as np
from PIL import Image, ImageEnhance
import cv2

# Configuration for High Resolution (4K-like)
ASCII_WIDTH = 480          # Massive width for high detail
NUM_FRAMES = 120           # Increased frames for a longer drawing animation
FPS = 30                   # Standard video framerate

# ASCII characters for the portrait, from light to dark
ASCII_CHARS = " .:-=+*#%@@"

# Video rendering configurations
CHAR_PIXEL_SIZE = 12       # Size of each ASCII character in the video (pixels)
FONT = cv2.FONT_HERSHEY_PLAIN
FONT_SCALE = 0.55
FONT_THICKNESS = 1


def grayscale_to_char(gray_value):
    """Convert a grayscale pixel value (0-255) to an ASCII character."""
    # Map 0-255 to indices 0-10 in ASCII_CHARS
    idx = min(int(gray_value / 25.5), len(ASCII_CHARS) - 1)
    return ASCII_CHARS[idx]


def preprocess_image(image_path):
    """Load the image, convert to grayscale, enhance contrast, and resize it."""
    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: Could not find the image '{image_path}'. Please provide a valid image path.")
        sys.exit(1)

    gray_img = img.convert('L')  # Convert to grayscale

    # Boost contrast to make facial features pop in ASCII format
    enhancer = ImageEnhance.Contrast(gray_img)
    gray_img = enhancer.enhance(1.5)

    # Calculate target height based on original aspect ratio
    aspect_ratio = gray_img.height / gray_img.width
    # Divide by 2 because text characters are usually twice as tall as they are wide
    target_height = int(round(ASCII_WIDTH * aspect_ratio / 2)) 

    # Resize to the massive ASCII grid dimensions
    resized_img = gray_img.resize((ASCII_WIDTH, target_height), Image.LANCZOS)
    arr = np.array(resized_img)
    return arr, target_height


def build_final_ascii_grid(arr, target_height):
    """Build the final ASCII grid from the preprocessed grayscale image."""
    ascii_grid = []
    for row in range(target_height):
        row_chars = []
        for col in range(ASCII_WIDTH):
            char = grayscale_to_char(arr[row, col])
            row_chars.append(char)
        ascii_grid.append(row_chars)
    return ascii_grid


def generate_frames(ascii_grid, target_height, num_frames):
    """Generate animation frames by progressively painting the ASCII grid row by row."""
    num_rows = target_height
    frames = []

    # Calculate how many rows to draw per frame
    rows_per_frame = max(1, num_rows // num_frames)

    current_grid = [[' ' for _ in range(ASCII_WIDTH)] for _ in range(num_rows)]
    rows_drawn = 0

    for t in range(num_frames):
        # Add new rows to the current grid
        for _ in range(rows_per_frame):
            if rows_drawn < num_rows:
                current_grid[rows_drawn] = ascii_grid[rows_drawn]
                rows_drawn += 1

        # Convert the 2D text grid into an actual image frame
        frame_img = render_text_to_image(current_grid, target_height)
        frames.append(frame_img)

        if rows_drawn >= num_rows and t == num_frames - 1:
            break

    # Ensure we have exactly `num_frames` by repeating the last frame
    while len(frames) < num_frames:
        frames.append(frames[-1])

    return frames


def render_text_to_image(grid, target_height):
    """Render a 2D list of characters into an OpenCV image (numpy array)."""
    img_width = ASCII_WIDTH * CHAR_PIXEL_SIZE
    img_height = target_height * CHAR_PIXEL_SIZE
    
    # Create a black background image (3 color channels)
    img = np.zeros((img_height, img_width, 3), dtype=np.uint8)

    # Draw each character onto the image
    for row in range(target_height):
        for col in range(ASCII_WIDTH):
            char = grid[row][col]
            if char != ' ':  # Skip spaces to save processing time
                x = col * CHAR_PIXEL_SIZE
                y = (row + 1) * CHAR_PIXEL_SIZE - 2 # Adjust vertical alignment
                cv2.putText(img, char, (x, y), FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS, cv2.LINE_AA)
                
    return img


def save_video(frames, target_height, output_video, fps):
    """Save the animation frames as a video using OpenCV."""
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

    for frame in frames:
        writer.write(frame)

    writer.release()


def print_final_ascii(ascii_grid, target_height):
    """Print the final ASCII portrait to the console."""
    separator = "=" * 80
    print("\n" + separator + "\nFinal ASCII Portrait (High Res):\n" + separator)
    for row in ascii_grid:
        print("".join(row))
    print()


def generate_ascii_animation(image_path, output_video="portrait_ascii_4k.mp4"):
    """Main function to generate the ASCII portrait animation from an image."""
    print("Processing image for 4K-like ASCII...")
    arr, target_height = preprocess_image(image_path)

    print("Generating high-res ASCII grid...")
    ascii_grid = build_final_ascii_grid(arr, target_height)

    print("Rendering animation frames (this may take a moment)...")
    frames = generate_frames(ascii_grid, target_height, NUM_FRAMES)

    print("Saving 4K-like video...")
    save_video(frames, target_height, output_video, FPS)

    # Print the final ASCII art to the console
    print_final_ascii(ascii_grid, target_height)

    print(f"\nAnimation saved to: {output_video}")


if __name__ == "__main__":
    # Accept optional image path as command-line argument, default to "portrait.jpg"
    image_path = sys.argv[1] if len(sys.argv) > 1 else "portrait.jpg"
    generate_ascii_animation(image_path)
