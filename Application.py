# Import Libraries
import numpy as np
import cv2
import os
import operator
from string import ascii_uppercase
import tkinter as tk
from PIL import Image, ImageTk

from hunspell import Hunspell
import enchant

# Fixed legacy loader
from tensorflow.python.keras.saving import model_config

os.environ["THEANO_FLAGS"] = "device=cuda, assert_no_cpu_op=True"

# =======================================
# Application Class
# =======================================
class Application:
    def __init__(self):

        # Spell checker
        self.hs = Hunspell('en_US')
        self.vs = cv2.VideoCapture(0)
        self.current_image = None
        self.current_image2 = None

        # ===========================
        # Load Models
        # ===========================
        self.loaded_model = self.load_model("Models\\model.json", "Models\\model.h5")
        
        # Load specialized models with error handling
        try:
            self.loaded_model_dru = self.load_model("Models\\model-dru.json", "Models\\model-dru.h5")
        except FileNotFoundError:
            print("[WARNING] model-dru not found, skipping...")
            self.loaded_model_dru = None
            
        try:
            self.loaded_model_tkdi = self.load_model("Models\\model-tkdi.json", "Models\\model-tkdi.h5")
        except FileNotFoundError:
            print("[WARNING] model-tkdi not found, skipping...")
            self.loaded_model_tkdi = None
            
        try:
            self.loaded_model_smn = self.load_model("Models\\model-smn.json", "Models\\model-smn.h5")
        except FileNotFoundError:
            print("[WARNING] model-smn not found, skipping...")
            self.loaded_model_smn = None

        # ===========================
        # Counters
        # ===========================
        self.ct = {'blank': 0}
        for i in ascii_uppercase:
            self.ct[i] = 0
        self.blank_flag = 0

        # ===========================
        # GUI Setup
        # ===========================
        self.root = tk.Tk()
        self.root.title("Sign Language To Text Conversion")
        self.root.geometry("1200x900")
        self.root.configure(bg='#f0f0f0')

        # Video Panel
        self.video_frame = tk.Frame(self.root, bg='white', relief='raised', bd=2)
        self.video_frame.place(x=10, y=10, width=640, height=480)
        self.panel = tk.Label(self.video_frame, bg='white')
        self.panel.pack(expand=True, fill='both', padx=10, pady=10)

        # Processed Panel
        self.processed_frame = tk.Frame(self.root, bg='white', relief='raised', bd=2)
        self.processed_frame.place(x=660, y=10, width=480, height=480)
        self.panel2 = tk.Label(self.processed_frame, bg='white')
        self.panel2.pack(expand=True, fill='both', padx=10, pady=10)

        # Text Display
        self.panel3 = tk.Label(self.root, text="Empty", font=("Segoe UI", 16), fg="#d03d2a")
        self.panel3.place(x=10, y=500)
        self.panel4 = tk.Label(self.root, text=" ", font=("Segoe UI", 16), fg="#27ae60")
        self.panel4.place(x=10, y=540)
        self.panel5 = tk.Label(self.root, text="", font=("Segoe UI", 16), fg="#8e44ad")
        self.panel5.place(x=10, y=580)

        # Buttons for suggestions
        self.bt1 = tk.Button(self.root, text="", command=self.action1)
        self.bt1.place(x=10, y=620, width=150, height=40)
        self.bt2 = tk.Button(self.root, text="", command=self.action2)
        self.bt2.place(x=170, y=620, width=150, height=40)
        self.bt3 = tk.Button(self.root, text="", command=self.action3)
        self.bt3.place(x=330, y=620, width=150, height=40)

        # Initialize text
        self.str = ""
        self.word = " "
        self.current_symbol = "Empty"

        # Start video loop
        self.video_loop()

        # Start GUI
        self.root.protocol('WM_DELETE_WINDOW', self.destructor)
        self.root.mainloop()

    # ===========================
    # Load model helper
    # ===========================
    def load_model(self, json_path, weights_path):
        if not os.path.exists(json_path) or not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model files not found: {json_path} or {weights_path}")
        with open(json_path, "r") as json_file:
            model_json = json_file.read()
        model = model_config.model_from_json(model_json)
        model.load_weights(weights_path)
        print(f"[INFO] Loaded model from {json_path}")
        return model

    # ===========================
    # Video loop
    # ===========================
    def video_loop(self):
        ok, frame = self.vs.read()
        if ok:
            cv2image = cv2.flip(frame, 1)
            x1, y1 = 200, 10
            x2, y2 = 600, 410
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

            cv2image = cv2.cvtColor(cv2image, cv2.COLOR_BGR2RGBA)
            self.current_image = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=self.current_image)
            self.panel.imgtk = imgtk
            self.panel.config(image=imgtk)

            roi = cv2image[y1:y2, x1:x2]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 2)
            th3 = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 11, 2)
            ret, res = cv2.threshold(th3, 70, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            self.predict(res)

            self.current_image2 = Image.fromarray(res)
            imgtk2 = ImageTk.PhotoImage(image=self.current_image2)
            self.panel2.imgtk = imgtk2
            self.panel2.config(image=imgtk2)

            # Update GUI
            self.panel3.config(text=self.current_symbol)
            self.panel4.config(text=self.word)
            self.panel5.config(text=self.str)

            # Update suggestion buttons
            try:
                predicts = self.hs.suggest(self.word)
                self.bt1.config(text=predicts[0] if len(predicts) > 0 else "")
                self.bt2.config(text=predicts[1] if len(predicts) > 1 else "")
                self.bt3.config(text=predicts[2] if len(predicts) > 2 else "")
            except:
                self.bt1.config(text="")
                self.bt2.config(text="")
                self.bt3.config(text="")

        self.root.after(5, self.video_loop)

    # ===========================
    # Prediction (FIXED)
    # ===========================
    def predict(self, test_image):
        # Resize and normalize
        test_image = cv2.resize(test_image, (128, 128))
        test_image = test_image.astype('float32') / 255.0
        test_image = np.expand_dims(test_image, axis=0)
        test_image = np.expand_dims(test_image, axis=-1)

        # Base prediction
        try:
            result = self.loaded_model.predict(test_image, verbose=0)
        except:
            result = self.loaded_model(test_image, training=False).numpy()

        # Base prediction dictionary
        prediction = {'blank': result[0][0]}
        for i, letter in enumerate(ascii_uppercase):
            prediction[letter] = result[0][i+1]

        # Sort and choose symbol
        prediction = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)
        self.current_symbol = prediction[0][0]

        # Layered predictions for ambiguous letters
        if self.current_symbol in ['D','R','U'] and self.loaded_model_dru:
            try:
                result_dru = self.loaded_model_dru.predict(test_image, verbose=0)
            except:
                result_dru = self.loaded_model_dru(test_image, training=False).numpy()
            tmp = {k: result_dru[0][i] for i, k in enumerate(['D','R','U'])}
            self.current_symbol = max(tmp, key=tmp.get)
            
        if self.current_symbol in ['D','I','K','T'] and self.loaded_model_tkdi:
            try:
                result_tkdi = self.loaded_model_tkdi.predict(test_image, verbose=0)
            except:
                result_tkdi = self.loaded_model_tkdi(test_image, training=False).numpy()
            tmp = {k: result_tkdi[0][i] for i, k in enumerate(['D','I','K','T'])}
            self.current_symbol = max(tmp, key=tmp.get)
            
        if self.current_symbol in ['M','N','S'] and self.loaded_model_smn:
            try:
                result_smn = self.loaded_model_smn.predict(test_image, verbose=0)
            except:
                result_smn = self.loaded_model_smn(test_image, training=False).numpy()
            tmp = {k: result_smn[0][i] for i, k in enumerate(['M','N','S'])}
            self.current_symbol = max(tmp, key=tmp.get)

        # Update counters
        if self.current_symbol == 'blank':
            for i in ascii_uppercase:
                self.ct[i] = 0
        self.ct[self.current_symbol] += 1

        if self.ct[self.current_symbol] > 60:
            for i in ascii_uppercase:
                if i != self.current_symbol and abs(self.ct[self.current_symbol]-self.ct[i]) <= 20:
                    self.ct['blank'] = 0
                    for j in ascii_uppercase:
                        self.ct[j] = 0
                    return

            self.ct['blank'] = 0
            for j in ascii_uppercase:
                self.ct[j] = 0

            if self.current_symbol == 'blank':
                if self.blank_flag == 0:
                    self.blank_flag = 1
                    if len(self.str) > 0:
                        self.str += " "
                    self.str += self.word
                    self.word = ""
            else:
                if len(self.str) > 16:
                    self.str = ""
                self.blank_flag = 0
                self.word += self.current_symbol

    # ===========================
    # Suggestion Buttons
    # ===========================
    def action1(self):
        try:
            predicts = self.hs.suggest(self.word)
            if len(predicts) > 0:
                self.word = ""
                self.str += " " + predicts[0]
        except:
            pass

    def action2(self):
        try:
            predicts = self.hs.suggest(self.word)
            if len(predicts) > 1:
                self.word = ""
                self.str += " " + predicts[1]
        except:
            pass

    def action3(self):
        try:
            predicts = self.hs.suggest(self.word)
            if len(predicts) > 2:
                self.word = ""
                self.str += " " + predicts[2]
        except:
            pass

    # ===========================
    # Destructor
    # ===========================
    def destructor(self):
        print("[INFO] Closing Application...")
        self.root.destroy()
        self.vs.release()
        cv2.destroyAllWindows()


# ===========================
# Run Application
# ===========================
if __name__ == "__main__":
    print("[INFO] Starting Application...")
    try:
        Application()
    except Exception as e:
        print(f"[ERROR] Application failed to start: {e}")
        import traceback
        traceback.print_exc()