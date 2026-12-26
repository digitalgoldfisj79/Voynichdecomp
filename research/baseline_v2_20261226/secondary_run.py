from secondary import job,mp
if __name__=='__main__':
 with mp.Pool(4) as p:p.map(job,[(a,k,i) for k in ["candidate","syncold","syncv2"] for i in range(10 if k=="candidate" else 20) for a in ["g25","f16"] if k=="candidate" or a=="g25"],chunksize=1)
