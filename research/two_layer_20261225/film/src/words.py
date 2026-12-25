from faster_whisper import WhisperModel; import json,sys,subprocess,numpy as np
A=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',sys.argv[1],'-ar','16000','-ac','1','-f','f32le','-'],capture_output=True).stdout,np.float32)
m=WhisperModel('small.en',compute_type='int8',cpu_threads=2); s,_=m.transcribe(A,word_timestamps=True,beam_size=5); W=[(w.word.strip(),round(w.start,2),round(w.end,2)) for x in s for w in x.words]; json.dump(W,open(sys.argv[2],'w')); print(' '.join(w for w,*_ in W))
