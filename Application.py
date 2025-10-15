# Importing Libraries

import numpy as np

import cv2
import os, sys
import time
import operator

from string import ascii_uppercase

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

from hunspell import Hunspell
import enchant

from keras.models import model_from_json

os.environ["THEANO_FLAGS"] = "device=cuda, assert_no_cpu_op=True"

#Application :

class Application:

    def __init__(self):

        self.hs = Hunspell('en_US')
        self.vs = cv2.VideoCapture(0)
        self.current_image = None
        self.current_image2 = None
        self.json_file = open("Models\model.json", "r")
        self.model_json = self.json_file.read()
        self.json_file.close()

        self.loaded_model = model_from_json(self.model_json)
        self.loaded_model.load_weights("Models\model.h5")

        self.json_file_dru = open("Models\model-dru.json" , "r")
        self.model_json_dru = self.json_file_dru.read()
        self.json_file_dru.close()

        self.loaded_model_dru = model_from_json(self.model_json_dru)
        self.loaded_model_dru.load_weights("Models\model-dru.h5")
        self.json_file_tkdi = open("Models\model-tkdi.json" , "r")
        self.model_json_tkdi = self.json_file_tkdi.read()
        self.json_file_tkdi.close()

        self.loaded_model_tkdi = model_from_json(self.model_json_tkdi)
        self.loaded_model_tkdi.load_weights("Models\model-tkdi.h5")
        self.json_file_smn = open("Models\model-smn.json" , "r")
        self.model_json_smn = self.json_file_smn.read()
        self.json_file_smn.close()

        self.loaded_model_smn = model_from_json(self.model_json_smn)
        self.loaded_model_smn.load_weights("Models\model-smn.h5")

        self.ct = {}
        self.ct['blank'] = 0
        self.blank_flag = 0

        for i in ascii_uppercase:
          self.ct[i] = 0
        
        print("Loaded model from disk")

        self.root = tk.Tk()
        self.root.title("Sign Language To Text Conversion")
        self.root.protocol('WM_DELETE_WINDOW', self.destructor)
        self.root.geometry("1200x900")
        self.root.configure(bg='#f0f0f0')
        
        # Configure grid weights for responsive layout
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_columnconfigure(2, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_rowconfigure(3, weight=1)
        self.root.grid_rowconfigure(4, weight=1)
        self.root.grid_rowconfigure(5, weight=1)

        # Title
        self.title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        self.title_frame.grid(row=0, column=0, columnspan=3, sticky='ew', padx=10, pady=(10,20))
        self.title_frame.grid_propagate(False)
        
        self.T = tk.Label(self.title_frame, text="Sign Language To Text Conversion", 
                         font=("Segoe UI", 28, "bold"), fg='white', bg='#2c3e50')
        self.T.pack(expand=True)

        # Main video panel
        self.video_frame = tk.Frame(self.root, bg='white', relief='raised', bd=2)
        self.video_frame.grid(row=1, column=0, columnspan=2, rowspan=3, sticky='nsew', padx=(20,10), pady=10)
        
        self.panel = tk.Label(self.video_frame, bg='white', relief='sunken', bd=1)
        self.panel.pack(expand=True, fill='both', padx=10, pady=10)
        
        # Processed image panel
        self.processed_frame = tk.Frame(self.root, bg='white', relief='raised', bd=2)
        self.processed_frame.grid(row=1, column=2, sticky='nsew', padx=(10,20), pady=10)
        
        self.processed_label = tk.Label(self.processed_frame, text="Processed Image", 
                                      font=("Segoe UI", 12, "bold"), bg='white')
        self.processed_label.pack(pady=(10,5))
        
        self.panel2 = tk.Label(self.processed_frame, bg='white', relief='sunken', bd=1)
        self.panel2.pack(expand=True, fill='both', padx=10, pady=(0,10))

        # Results section
        self.results_frame = tk.Frame(self.root, bg='#ecf0f1', relief='raised', bd=2)
        self.results_frame.grid(row=4, column=0, columnspan=3, sticky='ew', padx=20, pady=10)
        
        # Character section
        self.char_frame = tk.Frame(self.results_frame, bg='#ecf0f1')
        self.char_frame.pack(fill='x', padx=20, pady=10)
        
        self.T1 = tk.Label(self.char_frame, text="Character:", font=("Segoe UI", 16, "bold"), 
                          bg='#ecf0f1', fg='#2c3e50')
        self.T1.pack(side='left', padx=(0,10))
        
        self.panel3 = tk.Label(self.char_frame, text="Empty", font=("Segoe UI", 16), 
                              bg='#ecf0f1', fg="#d03d2a", relief='sunken', bd=1, padx=20, pady=5)
        self.panel3.pack(side='left', fill='x', expand=True)

        # Word section
        self.word_frame = tk.Frame(self.results_frame, bg='#ecf0f1')
        self.word_frame.pack(fill='x', padx=20, pady=10)
        
        self.T2 = tk.Label(self.word_frame, text="Word:", font=("Segoe UI", 16, "bold"), 
                          bg='#ecf0f1', fg='#2c3e50')
        self.T2.pack(side='left', padx=(0,10))
        
        self.panel4 = tk.Label(self.word_frame, text=" ", font=("Segoe UI", 16), 
                              bg='#ecf0f1', fg='#27ae60', relief='sunken', bd=1, padx=20, pady=5)
        self.panel4.pack(side='left', fill='x', expand=True)

        # Sentence section
        self.sentence_frame = tk.Frame(self.results_frame, bg='#ecf0f1')
        self.sentence_frame.pack(fill='x', padx=20, pady=10)
        
        self.T3 = tk.Label(self.sentence_frame, text="Sentence:", font=("Segoe UI", 16, "bold"), 
                          bg='#ecf0f1', fg='#2c3e50')
        self.T3.pack(side='left', padx=(0,10))
        
        self.panel5 = tk.Label(self.sentence_frame, text="", font=("Segoe UI", 16), 
                              bg='#ecf0f1', fg='#8e44ad', relief='sunken', bd=1, padx=20, pady=5)
        self.panel5.pack(side='left', fill='x', expand=True)

        # Suggestions section
        self.suggestions_frame = tk.Frame(self.root, bg='#ecf0f1', relief='raised', bd=2)
        self.suggestions_frame.grid(row=5, column=0, columnspan=3, sticky='ew', padx=20, pady=10)
        
        self.T4 = tk.Label(self.suggestions_frame, text="Suggestions:", font=("Segoe UI", 16, "bold"), 
                          bg='#ecf0f1', fg='#e67e22')
        self.T4.pack(pady=(15,10))
        
        # Buttons frame
        self.buttons_frame = tk.Frame(self.suggestions_frame, bg='#ecf0f1')
        self.buttons_frame.pack(pady=(0,15))
        
        # Modern styled buttons
        button_style = {
            'font': ("Segoe UI", 12, "bold"),
            'bg': '#3498db',
            'fg': 'white',
            'relief': 'flat',
            'bd': 0,
            'padx': 20,
            'pady': 10,
            'width': 15,
            'cursor': 'hand2'
        }
        
        self.bt1 = tk.Button(self.buttons_frame, command=self.action1, **button_style)
        self.bt1.pack(side='left', padx=10)
        
        self.bt2 = tk.Button(self.buttons_frame, command=self.action2, **button_style)
        self.bt2.pack(side='left', padx=10)
        
        self.bt3 = tk.Button(self.buttons_frame, command=self.action3, **button_style)
        self.bt3.pack(side='left', padx=10)
        
        # Hover effects for buttons
        def on_enter(e):
            e.widget['bg'] = '#2980b9'
            
        def on_leave(e):
            e.widget['bg'] = '#3498db'
            
        for btn in [self.bt1, self.bt2, self.bt3]:
            btn.bind("<Enter>", on_enter)
            btn.bind("<Leave>", on_leave)

        self.str = ""
        self.word = " "
        self.current_symbol = "Empty"
        self.photo = "Empty"
        self.video_loop()


    def video_loop(self):
        ok, frame = self.vs.read()

        if ok:
            cv2image = cv2.flip(frame, 1)

            x1 = int(0.5 * frame.shape[1])
            y1 = 10
            x2 = frame.shape[1] - 10
            y2 = int(0.5 * frame.shape[1])

            cv2.rectangle(frame, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 0, 0) ,1)
            cv2image = cv2.cvtColor(cv2image, cv2.COLOR_BGR2RGBA)

            self.current_image = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image = self.current_image)

            self.panel.imgtk = imgtk
            self.panel.config(image = imgtk)

            cv2image = cv2image[y1 : y2, x1 : x2]

            gray = cv2.cvtColor(cv2image, cv2.COLOR_BGR2GRAY)

            blur = cv2.GaussianBlur(gray, (5, 5), 2)

            th3 = cv2.adaptiveThreshold(blur, 255 ,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

            ret, res = cv2.threshold(th3, 70, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            self.predict(res)

            self.current_image2 = Image.fromarray(res)

            imgtk = ImageTk.PhotoImage(image = self.current_image2)

            self.panel2.imgtk = imgtk
            self.panel2.config(image = imgtk)

            self.panel3.config(text = self.current_symbol, font = ("Segoe UI", 16))

            self.panel4.config(text = self.word, font = ("Segoe UI", 16))

            self.panel5.config(text = self.str, font = ("Segoe UI", 16))

            predicts = self.hs.suggest(self.word)
            
            if(len(predicts) > 1):

                self.bt1.config(text = predicts[0], font = ("Segoe UI", 12, "bold"))

            else:

                self.bt1.config(text = "")

            if(len(predicts) > 2):

                self.bt2.config(text = predicts[1], font = ("Segoe UI", 12, "bold"))

            else:

                self.bt2.config(text = "")

            if(len(predicts) > 3):

                self.bt3.config(text = predicts[2], font = ("Segoe UI", 12, "bold"))

            else:

                self.bt3.config(text = "")


        self.root.after(5, self.video_loop)

    def predict(self, test_image):

        test_image = cv2.resize(test_image, (128, 128))

        result = self.loaded_model.predict(test_image.reshape(1, 128, 128, 1))


        result_dru = self.loaded_model_dru.predict(test_image.reshape(1 , 128 , 128 , 1))

        result_tkdi = self.loaded_model_tkdi.predict(test_image.reshape(1 , 128 , 128 , 1))

        result_smn = self.loaded_model_smn.predict(test_image.reshape(1 , 128 , 128 , 1))

        prediction = {}

        prediction['blank'] = result[0][0]

        inde = 1

        for i in ascii_uppercase:

            prediction[i] = result[0][inde]

            inde += 1

        #LAYER 1

        prediction = sorted(prediction.items(), key = operator.itemgetter(1), reverse = True)

        self.current_symbol = prediction[0][0]


        #LAYER 2

        if(self.current_symbol == 'D' or self.current_symbol == 'R' or self.current_symbol == 'U'):

            prediction = {}

            prediction['D'] = result_dru[0][0]
            prediction['R'] = result_dru[0][1]
            prediction['U'] = result_dru[0][2]

            prediction = sorted(prediction.items(), key = operator.itemgetter(1), reverse = True)

            self.current_symbol = prediction[0][0]

        if(self.current_symbol == 'D' or self.current_symbol == 'I' or self.current_symbol == 'K' or self.current_symbol == 'T'):

            prediction = {}

            prediction['D'] = result_tkdi[0][0]
            prediction['I'] = result_tkdi[0][1]
            prediction['K'] = result_tkdi[0][2]
            prediction['T'] = result_tkdi[0][3]

            prediction = sorted(prediction.items(), key = operator.itemgetter(1), reverse = True)

            self.current_symbol = prediction[0][0]

        if(self.current_symbol == 'M' or self.current_symbol == 'N' or self.current_symbol == 'S'):

            prediction1 = {}

            prediction1['M'] = result_smn[0][0]
            prediction1['N'] = result_smn[0][1]
            prediction1['S'] = result_smn[0][2]

            prediction1 = sorted(prediction1.items(), key = operator.itemgetter(1), reverse = True)

            if(prediction1[0][0] == 'S'):

                self.current_symbol = prediction1[0][0]

            else:

                self.current_symbol = prediction[0][0]
        
        if(self.current_symbol == 'blank'):

            for i in ascii_uppercase:
                self.ct[i] = 0

        self.ct[self.current_symbol] += 1

        if(self.ct[self.current_symbol] > 60):

            for i in ascii_uppercase:
                if i == self.current_symbol:
                    continue

                tmp = self.ct[self.current_symbol] - self.ct[i]

                if tmp < 0:
                    tmp *= -1

                if tmp <= 20:
                    self.ct['blank'] = 0

                    for i in ascii_uppercase:
                        self.ct[i] = 0
                    return

            self.ct['blank'] = 0

            for i in ascii_uppercase:
                self.ct[i] = 0

            if self.current_symbol == 'blank':

                if self.blank_flag == 0:
                    self.blank_flag = 1

                    if len(self.str) > 0:
                        self.str += " "

                    self.str += self.word

                    self.word = ""

            else:

                if(len(self.str) > 16):
                    self.str = ""

                self.blank_flag = 0

                self.word += self.current_symbol

    def action1(self):

        predicts = self.hs.suggest(self.word)

        if(len(predicts) > 0):

            self.word = ""

            self.str += " "

            self.str += predicts[0]

    def action2(self):

        predicts = self.hs.suggest(self.word)

        if(len(predicts) > 1):
            self.word = ""
            self.str += " "
            self.str += predicts[1]

    def action3(self):

        predicts = self.hs.suggest(self.word)

        if(len(predicts) > 2):
            self.word = ""
            self.str += " "
            self.str += predicts[2]

    def action4(self):

        predicts = self.hs.suggest(self.word)

        if(len(predicts) > 3):
            self.word = ""
            self.str += " "
            self.str += predicts[3]

    def action5(self):

        predicts = self.hs.suggest(self.word)

        if(len(predicts) > 4):
            self.word = ""
            self.str += " "
            self.str += predicts[4]
            
    def destructor(self):

        print("Closing Application...")

        self.root.destroy()
        self.vs.release()
        cv2.destroyAllWindows()
    
print("Starting Application...")

(Application()).root.mainloop()