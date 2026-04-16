import time, easyocr
for i in range(5):
    try:
        easyocr.Reader(['en'], gpu=False)
        print('Done')
        break
    except Exception as e:
        print(f'Attempt {i+1} failed: {e}. Retrying...')
        time.sleep(3)
