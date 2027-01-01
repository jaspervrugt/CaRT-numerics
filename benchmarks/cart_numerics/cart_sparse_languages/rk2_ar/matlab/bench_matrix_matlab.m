function bench_matrix_matlab(fixture_dir,result_dir)
    % Serial three-repeat timing of matrix RK2-AR on the common fixtures.
    % Run only after other language/timing jobs have completed.
    files = dir(fullfile(fixture_dir,'*.input'));
    for i = 1:numel(files)
        u = fopen(fullfile(files(i).folder,files(i).name),'r','ieee-le');
        d = fread(u,4,'int32');
        model = d(1);
        n = d(2);
        np = d(3);
        f = fread(u,[n,4],'double');
        z = fread(u,5,'double');
        a = fread(u,5,'double');
        p = fread(u,np,'double');
        fclose(u);
        for jacobian = [false,true]
            suffix = '.matlab.q';
            if jacobian
                suffix = '.matlab';
            end
            target = fullfile(result_dir,[files(i).name,suffix]);
            if isfile(target)
                continue;
            end
            cart_matrix_sim(f(1:8,:),z,a,p,model==1,.001,.001,jacobian);
            wall = zeros(3,1);
            cpu = wall;
            for k = 1:3
                % Preserve each complete warmed trial for safe resumption.
                trial = sprintf('%s.repeat%d',target,k);
                width = np*jacobian;
                if isfile(trial)
                    u = fopen(trial,'r','ieee-le');
                    data = fread(u,inf,'double');
                    fclose(u);
                    assert(numel(data)==2+n*(1+width));
                    assert(all(isfinite(data)));
                    wall(k) = data(1);
                    cpu(k) = data(2);
                    q = data(3:2+n);
                    J = reshape(data(3+n:end),n,width);
                else
                    c = cputime;
                    t = tic;
                    [q,J] = cart_matrix_sim(f,z,a,p,model==1,  .001, ...
                        .001,jacobian);
                    wall(k) = toc(t);
                    cpu(k) = cputime-c;
                    assert(all(isfinite(q)) && all(isfinite(J),'all'));
                    u = fopen([trial,'.partial'],'w','ieee-le');
                    fwrite(u,[wall(k);cpu(k);q;J(:)],'double');
                    fclose(u);
                    movefile([trial,'.partial'],trial);
                end
                fprintf('%s %s repeat %d CPU %.3f\n',files(i).name, ...
                    suffix,k,cpu(k));
            end
            assert(all(isfinite(q)) && all(isfinite(J),'all'));
            u = fopen([target,'.tmp'],'w','ieee-le');
            fwrite(u,[wall;cpu;q;J(:)],'double');
            fclose(u);
            movefile([target,'.tmp'],target,'f');
        end
    end
    u = fopen(fullfile(result_dir,'matlab_complete.txt'),'w');
    fprintf(u,'MATLAB timing complete.\n');
    fclose(u);
end

