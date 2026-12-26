from secondary import job,mp
if __name__=='__main__':
 with mp.Pool(3) as p:p.map(job,[(a,k,i) for k in ['ref','first','next','again'] for i in range(10 if k=='again' else 16) for a in ['g25','f16']],chunksize=1)
