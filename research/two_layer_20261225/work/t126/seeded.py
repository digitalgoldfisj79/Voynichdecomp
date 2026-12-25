import sys,random,runpy; random.seed(int(sys.argv[1])); s=sys.argv[2]; sys.argv=[s]+sys.argv[3:]; runpy.run_path(s,run_name='__main__')
