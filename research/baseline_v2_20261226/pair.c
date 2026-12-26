#include <string.h>
int pairs(const char **w,int count,double *o){
 int pos=0,d[128];
 for(int u=0;u<count;u++){
  const char *a=w[u];int m=strlen(a);if(m<1 || m>=128)return -1;
  for(int v=u;v<count;v++){
   const char *b=w[v];int n=strlen(b);if(n>=128)return -1;
   for(int j=0;j<=n;j++)d[j]=j;
   for(int i=1;i<=m;i++){int diag=d[0];d[0]=i;for(int j=1;j<=n;j++){
     int x=diag+(a[i-1]!=b[j-1]);diag=d[j];if(x>d[j]+1)x=d[j]+1;if(x>d[j-1]+1)x=d[j-1]+1;d[j]=x;}}
   o[pos++]=(double)d[n]/m;
  }
 }
 return pos;
}
