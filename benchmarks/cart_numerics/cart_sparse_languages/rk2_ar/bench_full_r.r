# Standalone R benchmark: full sparse RHS, warm then repeat serially.
args<-commandArgs(trailingOnly=TRUE);
source(args[1]);
path<-args[2];
out<-args[3];
reps<-as.integer(args[4])
con<-file(path,'rb');
d<-readBin(con,'integer',4,size=4,endian='little');
model<-d[1];
n<-d[2];
np<-d[3]
f<-matrix(readBin(con,'double',n*4,size=8,endian='little'),n,4)
z<-readBin(con,'double',5,size=8,endian='little');
a<-readBin(con,'double',5,size=8,endian='little');
p<-readBin(con,'double',np,size=8,endian='little');
close(con)
jacobian<-length(args)<5 || args[5]!='q'
run<-function(ff) cart_sparse_sim(ff,z,a,p,plus=model==1,jacobian=jacobian)
invisible(run(f[1:8,,drop=FALSE]));
cpu<-wall<-numeric(reps)
for(i in seq_len(reps)) {
  # Retain each completed warmed trial if the campaign is interrupted.
  trial<-paste0(out,'.repeat',i)
  width<-if(jacobian) np else 0L
  if(file.exists(trial)) {
    con<-file(trial,'rb')
    saved<-readBin(con,'double',2+n*(1+width),size=8,endian='little')
    close(con)
    stopifnot(length(saved)==2+n*(1+width),all(is.finite(saved)))
    wall[i]<-saved[1];
    cpu[i]<-saved[2]
    r<-list(q=saved[2+seq_len(n)],
            J=matrix(saved[-seq_len(2+n)],n,width))
  } else {
    gc();
    t<-proc.time();
    r<-run(f);
    d<-proc.time()-t
    cpu[i]<-d[['user.self']]+d[['sys.self']];
    wall[i]<-d[['elapsed']]
    stopifnot(all(is.finite(r$q)),all(is.finite(r$J)))
    con<-file(paste0(trial,'.partial'),'wb')
    writeBin(c(wall[i],cpu[i],r$q,as.numeric(r$J)),con,size=8,endian=
        'little')
    close(con)
    stopifnot(file.rename(paste0(trial,'.partial'),trial))
  }
  cat('repeat',i,'CPU',cpu[i],'wall',wall[i],'\n');
  flush.console()
}
stopifnot(all(is.finite(r$q)),all(is.finite(r$J)))
con<-file(out,'wb');
writeBin(c(wall,cpu,r$q,as.numeric(r$J)),con,size=8,endian='little');
close(con)
