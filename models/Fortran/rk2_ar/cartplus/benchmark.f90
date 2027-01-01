! ========================================================================
! SAGEhydrology | Fortran model source
! File: Fortran/rk2_ar/cartplus/benchmark.f90
!
! Independent model equations, analytic tangents and numerical support.
!
! SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
! Upstream model: Xia (2026). See the native model license notices.
! ========================================================================

! Run the daily RK2-AR solver for one packed fixture.
! INPUT ARGUMENTS:
! Command line: input fixture, output file, repeat or smoke mode.
! OUTPUT ARGUMENTS:
! Binary elapsed and CPU timings, daily Q and native J.
program bench
 use cartplus_model
 use iso_fortran_env,only:int32,int64
 implicit none
 character(1024)::input,output,arg
 integer(int32)::model,n,np,width,solver,ni
 integer(int32),allocatable::indices(:)
 real(dp),allocatable::f(:,:),p(:),seeds(:),q(:),jac(:,:),initial(:)
 real(dp)::z(5),area(5),rtol,atol,interval,times(3),cpus(3),c0,c1
 integer::u,v,i,j,nuse,reps
 integer(int64)::t0,t1,tickrate
 type(dual),allocatable::out(:),warm_out(:)
 call get_command_argument(1,input)
 call get_command_argument(2,output)
 call get_command_argument(3,arg)
 open(newunit=u,file=trim(input),access='stream',form='unformatted', &
     & status='old')
 read(u)model,n,np,width
 if(model/=1.or.np/=42.or.width/=L)error stop 'incorrect model or width'
 allocate(f(n,4),p(np),indices(width),seeds(width))
 read(u)f,z,area,p,indices,seeds,solver,rtol,atol,ni
 if(ni/=0.or.solver/=1)error stop 'unsupported configuration'
 read(u)interval
 close(u)
 if(interval/=1)error stop 'expected daily forcing'
 allocate(warm_out(8))
 call simulate(f(:8,:),z,area,p,rtol,atol,warm_out)
 nuse=n
 reps=3
 if(trim(arg)=='one')reps=1
 if(trim(arg)=='365')then
   nuse=min(n,365)
   reps=1
 endif
 if(trim(arg)=='smoke')then
   nuse=8
   reps=1
 endif
 allocate(out(nuse),q(nuse),jac(nuse,L))
 times=0
 cpus=0
 do i=1,reps
   call cpu_time(c0)
   call system_clock(t0,tickrate)
   call simulate(f(:nuse,:),z,area,p,rtol,atol,out)
   call system_clock(t1)
   call cpu_time(c1)
   cpus(i)=c1-c0
   times(i)=real(t1-t0,dp)/real(tickrate,dp)
   print *, 'rep',i,times(i)
 enddo
 do j=1,nuse
   q(j)=out(j)%v
   do i=1,L
     jac(j,i)=getd(out(j),i)
   enddo
 enddo
 if(.not.all(ieee_is_finite(q)).or..not.all(ieee_is_finite(jac)))error &
     & stop 'nonfinite output'
 open(newunit=v,file=trim(output),access='stream',form='unformatted', &
     & status='replace')
 write(v)times,cpus,q,jac
 close(v)
end program
