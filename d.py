from gtts import gTTS
text = "میری ٹماٹر کی فصل میں کالے دھبے آ رہے ہیں، کیا کروں؟"
tts = gTTS(text=text, lang='ur', slow=False)
tts.save("test_urdu.mp3")
print("Done!")