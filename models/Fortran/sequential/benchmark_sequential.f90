! Serial sequential benchmark, using one warmed run and timed repeats.
! INPUT ARGUMENTS:
! Command line: packed input fixture, output binary and run mode.
! OUTPUT ARGUMENTS:
! Binary file with elapsed seconds, discharge and optional Jacobian.
program bench
 use iso_fortran_env, only: real64,int32,int64
 use seq_primal, only: runQ=>simulate
 use seq_tangent10, only: runJ10=>simulate
 use seq_tangent37, only: runJ37=>simulate
 implicit none
 integer,parameter::dp=real64
 integer(int32)::n,np,joint
 integer::h,i,k,nr,limit
 integer(int64)::t0,t1,ct
 real(dp),allocatable::f(:,:),p(:),seed(:),q(:),j(:,:),tmp(:),zero(:,:), &
     & times(:)
 real(dp)::z(5),a(5),anchors(7)
 character(2048)::input,output,mode
 call get_command_argument(1,input);
 call get_command_argument(2,output);
 call get_command_argument(3,mode)
 open(newunit=h,file=trim(input),access='stream',form='unformatted', &
     & status='old')
 read(h)n,np,joint
 allocate(f(n,4),p(np),seed(np));
 read(h)f,z,a,p,seed;
 close(h)
 nr=3;
 limit=n
 if(trim(mode)=='smoke')then
  nr=1;
  limit=30
 endif
 allocate(q(limit),tmp(limit),j(limit,np*joint),zero(limit,0),times(nr))
 call run(8)
 do k=1,nr
  call system_clock(t0,ct);
  call run(limit);
  call system_clock(t1)
  times(k)=real(t1-t0,dp)/real(ct,dp)
  print *,k,times(k)
 enddo
 open(newunit=h,file=trim(output),access='stream',form='unformatted', &
     & status='replace')
 write(h)times,q,j
 close(h)
 contains
 ! Run both primal and (if requested) tangent interval maps.
 ! INPUT: m, number of daily records; forcing and parameters are host data.
 ! OUTPUT: q and j in the enclosing benchmark arrays.
 subroutine run(m)
 integer,intent(in)::m
 call runQ(f(:m,:),z,a,p,.false.,anchors,q(:m),zero(:m,:))
 if(joint/=0)then
  if(np==10)then
   call runJ10(f(:m,:),z,a,p,.true.,anchors,tmp(:m),j(:m,:))
  else
   call runJ37(f(:m,:),z,a,p,.true.,anchors,tmp(:m),j(:m,:))
  endif
  do i=1,np
   j(:m,i)=j(:m,i)*seed(i)
  enddo
 endif
 end subroutine
end program
