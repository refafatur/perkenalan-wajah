import cv2
import os


def collect(output_dir, person_name, max_imgs=200):
        pdir = os.path.join(output_dir, person_name)
        os.makedirs(pdir, exist_ok=True)
        cap = cv2.VideoCapture(0)
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.putText(frame, f'{person_name} {count}/{max_imgs}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0),2)
            cv2.imshow('collect', frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('c'):
                fname = os.path.join(pdir, f'{count:04d}.jpg')
                cv2.imwrite(fname, frame)
                count += 1
                print('Saved', fname)
                if count >= max_imgs:
                    break
            elif k == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--max', type=int, default=200)
    args = ap.parse_args()
    collect(args.out, args.name, args.max)