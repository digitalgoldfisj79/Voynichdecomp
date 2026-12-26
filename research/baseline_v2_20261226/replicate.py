from branch.accelerate import task,mp
if __name__=='__main__':
 with mp.Pool(6) as pool:pool.map(task,[(a,i) for i in range(20) for a in ['syncold','syncv2']],chunksize=1)
