args<-commandArgs(TRUE);
source(file.path(args[1],"cart_sequential.R"),encoding="UTF-8")
path<-args[2];
con<-file(path,"rb");
v<-readBin(con,"integer",3,size=4,endian="little")
n<-v[1];
np<-v[2];
joint<-v[3]!=0
f<-matrix(readBin(con,"double",n*4,size=8,endian="little"),n,4);
z<-readBin(con,"double",5);
a<-readBin(con,"double",5);
p<-readBin(con,"double",np);
seed<-readBin(con,"double",np);
close(con)
run<-function(ff)simulate_sequential(ff,z,a,p,joint,seed)
invisible(run(f[1:8,,drop=FALSE]));
times<-numeric();
smoke<-args[4]=="smoke"
for(i in seq_len(if(smoke)1 else 3)){
  times<-c(times,system.time(result<-
  run(if(smoke)f[1:30,,drop=FALSE] else f))[["elapsed"]]);
  cat(i,times[i],"\n");
  flush.console()
}
con<-file(args[3],"wb");
writeBin(as.double(c(times,result$q,result$j)),con,size=8,endian="little");
close(con)
