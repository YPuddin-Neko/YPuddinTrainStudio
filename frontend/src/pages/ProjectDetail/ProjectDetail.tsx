import { useCallback, useEffect, useMemo, useRef } from 'react';
import { Link, Navigate, useLocation, useParams, useSearchParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { ArrowRight, Loader2 } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { DatasetInfo, DatasetSource, FamilyInfo, JobListResponse } from '../../api/types';
import { useEventStream } from '../../events/useEventStream';
import { EVENT_TYPES } from '../../events/eventTypes';
import ProjectWorkspaceHeader from '../../components/projects/ProjectWorkspaceHeader';
import { useProjectVersions } from '../../components/projects/useProjectVersions';
import VersionResults from '../../components/projects/VersionResults';
import { useWorkspaceText } from '../../utils/workspaceText';
import { formatApiError } from '../../utils/errors';
import { modelConfigUrl, projectUrl, versionConfigUrl, type VersionedProject } from '../../utils/projectVersions';
import ProgressBar from '../../components/ProgressBar';
import { JobStatus } from '../Queue/jobPresentation';
import ProjectDataImport from './ProjectDataImport';
import ProjectOverview from './ProjectOverview';
import ProjectDataSummary from './ProjectDataSummary';
import DatasetPipelinePanel from '../../components/datasets/DatasetPipelinePanel';
import ProjectDatasetCards, { type WorkspaceDataset } from '../../components/datasets/ProjectDatasetCards';
import '../../styles/project-workspace.css';
import './project-data.css';

// The server looks for files changed outside the studio when the list is read, at most this often.
const RECHECK_MS = 10_000;
// Edits that change sidecar contents; the views showing them reload themselves, only counts may change.
const CONTENT_EDITS = new Set(['caption', 'tags', 'mask']);
type DatasetEvent = { dataset_id?: string; project_id?: string; version_id?: string; reason?: string };

export default function ProjectDetail() {
  const { id, versionId } = useParams<{ id: string; versionId: string }>();
  return <ProjectDetailContent key={`${id}/${versionId || 'active'}`} projectId={id || ''} versionId={versionId}/>;
}
function ProjectDetailContent({projectId: id, versionId}: {projectId: string; versionId?: string}) {
  const { t } = useTranslation();
  const text = useWorkspaceText();
  const client = useQueryClient();
  const location = useLocation();
  const [params] = useSearchParams();
  const legacyModels = params.get('step') === 'models';
  const step = params.get('step') === 'results' ? 'results' : params.get('step') === 'data' ? 'data' : 'overview';
  const projectQuery = useQuery({ queryKey: ['project', id], queryFn: () => apiClient.get<VersionedProject>(`/projects/${id}`, {silent:true}), enabled: !!id });
  const project = projectQuery.data || null;
  const versions = useProjectVersions(project, versionId);
  const archived = !!project?.archived || !!versions.current?.archived;
  const scopedReady = !versions.enabled || versions.current?.status === 'ready';
  const configQuery = useQuery({
    queryKey:['project-workspace-config',id,versionId],enabled:!!project && scopedReady,
    queryFn:()=>apiClient.get<Record<string,any>>(versionConfigUrl(id,versionId),{silent:true}),
  });
  const familiesQuery = useQuery({
    queryKey:['families'], queryFn:()=>apiClient.get<FamilyInfo[]>('/families',{silent:true}),
    enabled:!!project && scopedReady && step === 'data',
  });
  // The refresh button asks the server to look at the folders now instead of when next due.
  const checkFolders = useRef(false);
  const datasetsQuery = useQuery({
    queryKey:['project-workspace-datasets',id,versionId],enabled:!!project && scopedReady,
    queryFn:async()=>{
      const refresh=checkFolders.current; checkFolders.current=false;
      const rows=await apiClient.get<Array<DatasetInfo|DatasetSource>>(`/projects/${id}/datasets`,{params:{version_id:versionId,include_cache:false,...(refresh?{refresh:true}:{})},silent:true});
      return rows.map(item=>'source' in item?item as DatasetInfo:{source:item as DatasetSource}) as WorkspaceDataset[];
    },
    refetchInterval:query=>query.state.data?.some(item=>item.index_status==='indexing'||item.refreshing)?2000:false,
  });
  const jobsQuery = useQuery({
    queryKey:['project-workspace-active-jobs',id,versionId],enabled:!!project && scopedReady,
    queryFn:()=>apiClient.get<JobListResponse>('/jobs',{params:{project_id:id,version_id:versionId,status:'running,pausing,cancelling',page:1,page_size:5},silent:true}),
    refetchInterval:query=>query.state.data?.items.length?2000:false,
  });
  const refreshDatasetViews = useCallback(async (rows: WorkspaceDataset[]) => {
    const captionScopes = new Set(rows.map(row => JSON.stringify([id, versionId, row.source.id])));
    await Promise.all([
      ...rows.map(row => client.invalidateQueries({ queryKey: ['dataset-card-preview', row.source.id] })),
      client.invalidateQueries({ queryKey: ['project-versions', id] }, { cancelRefetch: false }),
      client.invalidateQueries({ queryKey: ['project', id] }, { cancelRefetch: false }),
      client.invalidateQueries({ queryKey: ['overview-data', id, versionId] }),
      client.invalidateQueries({ queryKey: ['dataset-pipeline', id, versionId] }),
      client.invalidateQueries({ queryKey: ['caption-datasets', id, versionId] }),
      client.invalidateQueries({ queryKey: ['caption-images', id, versionId] }),
      client.invalidateQueries({ predicate: query => ['caption-workspace-images', 'caption-stats'].includes(String(query.queryKey[0])) && captionScopes.has(String(query.queryKey[1])) }),
    ]);
  }, [client, id, versionId]);
  const datasetRefresh = useRef<Promise<boolean> | null>(null);
  const refetchDatasets = datasetsQuery.refetch;
  const refreshDatasets = useCallback((checkNow = false) => {
    if (datasetRefresh.current) return datasetRefresh.current;
    const pending = (async () => {
      checkFolders.current = checkNow;
      // The 'refreshing' request can still be reading the old counts when 'indexed' arrives.
      const result = await refetchDatasets();
      if (result.isError) return false;
      await refreshDatasetViews(result.data || []);
      return true;
    })();
    datasetRefresh.current = pending;
    const clear = () => { if (datasetRefresh.current === pending) datasetRefresh.current = null; };
    void pending.then(clear, clear);
    return pending;
  }, [refetchDatasets, refreshDatasetViews]);
  // Paint saves update their own gallery once per batch. Only background scans need a separate read.
  const pendingIndexes = useRef(new Set<string>());
  const finishIndex = useCallback((datasetId: string) => {
    if (!pendingIndexes.current.delete(datasetId)) return false;
    void client.invalidateQueries({ queryKey: ['dataset-image-catalog', datasetId] });
    return true;
  }, [client]);
  useEffect(() => {
    const rows = datasetsQuery.data || [];
    let completed = false;
    for (const row of rows) {
      if (row.refreshing || row.index_status === 'indexing') pendingIndexes.current.add(row.source.id);
      else if (row.index_status === 'ready' && finishIndex(row.source.id)) completed = true;
    }
    // A refresh in progress reloads the views itself once its list arrives.
    if (completed && !datasetRefresh.current) void refreshDatasetViews(rows);
  }, [datasetsQuery.data, finishIndex, refreshDatasetViews]);
  const imported = () => { void configQuery.refetch({ cancelRefetch: false }); return refreshDatasets(); };
  const datasetView = step === 'data' ? `data/${params.get('data_step') || 'datasets'}` : step;
  const previousDatasetView = useRef(datasetView);
  const datasetsLoadedAt = datasetsQuery.dataUpdatedAt;
  useEffect(() => {
    if (previousDatasetView.current === datasetView) return;
    previousDatasetView.current = datasetView;
    // Reading the list lets the server look for outside changes; the new stage loads its own data.
    if (project && scopedReady && step !== 'results' && Date.now() - datasetsLoadedAt >= RECHECK_MS) void refetchDatasets({ cancelRefetch: false });
  }, [datasetView, step, project, scopedReady, refetchDatasets, datasetsLoadedAt]);
  const datasetIds = useMemo(() => new Set((datasetsQuery.data || []).map(row => row.source.id)), [datasetsQuery.data]);
  useEventStream<DatasetEvent>(EVENT_TYPES.DATASET_CHANGED, event => {
    if (event.project_id && event.project_id !== id || event.version_id && event.version_id !== versionId) return;
    // An event naming only a dataset concerns this page when it is one of this version's datasets.
    if (!(event.dataset_id && datasetIds.has(event.dataset_id)) && !(event.project_id && event.version_id)) return;
    if (event.dataset_id && event.reason === 'refreshing') pendingIndexes.current.add(event.dataset_id);
    if (event.dataset_id && event.reason === 'indexed' && finishIndex(event.dataset_id) && datasetRefresh.current) {
      void refetchDatasets();
    }
    if (event.reason === 'refreshing' || CONTENT_EDITS.has(event.reason || '')) { void refetchDatasets({ cancelRefetch: false }); return; }
    void imported();
  });
  useEventStream(EVENT_TYPES.JOB_STATE, () => {void jobsQuery.refetch();void versions.refresh();});
  if (projectQuery.isPending) return <div role="status" className="workspace-loading"><Loader2 size={16} className="animate-spin"/>{text('正在打开项目…','Opening project…')}</div>;
  if (!project) return <div role="alert" className="workspace-message error">{projectQuery.error ? formatApiError(projectQuery.error) : text('项目不存在','Project not found')}<button type="button" className="ui-btn ui-btn-sm" onClick={() => void projectQuery.refetch()}>{t('common.retry')}</button></div>;
  if (legacyModels) return <Navigate replace to={modelConfigUrl(id, versionId || project.active_version_id)} state={location.state}/>;
  if (!versionId && project.active_version_id) {
    const search = params.has('step') ? location.search : `${location.search}${location.search ? '&' : '?'}step=overview`;
    return <Navigate replace to={{ pathname: projectUrl(id, project.active_version_id), search, hash: location.hash }} state={location.state}/>;
  }
  const config = configQuery.data;
  const captionFormats = Array.isArray(familiesQuery.data) ? familiesQuery.data.find(family=>family.name === config?.model?.family)?.caption_formats : undefined;
  const datasets = datasetsQuery.data || [];
  const jobs = jobsQuery.data?.items || [];
  const activeJob = jobs.find(job => ['running','pausing','cancelling'].includes(job.status));
  const unavailable = versions.enabled && !versions.loading && !versions.current;
  return <div className="project-workspace" data-step={step} data-testid="project-detail-page">
    <ProjectWorkspaceHeader project={project} versionId={versionId} versions={versions.versions} current={versions.current} active={step} refresh={versions.refresh} error={versions.error} title={step === 'overview' ? project.name : undefined} status={step === 'data' && datasetsQuery.data !== undefined ? <ProjectDataSummary datasets={datasets}/> : undefined}/>
    {unavailable && <div role="alert" className="workspace-message error">{text('该版本不存在或不属于当前项目。','This version does not belong to this project.')}<Link className="ui-link" to={projectUrl(id)}>{text('返回当前版本','Return to current version')}</Link></div>}
    {scopedReady && [{key:'config',query:configQuery,label:text('版本配置读取失败','Version configuration could not be loaded')},{key:'datasets',query:datasetsQuery,label:text('数据集列表读取失败','Dataset list could not be loaded')},{key:'jobs',query:jobsQuery,label:text('活动任务读取失败','Active jobs could not be loaded')}].map(item=>item.query.error && <div key={item.key} role="alert" className="workspace-message error">{item.label}: {formatApiError(item.query.error)}<button type="button" className="ui-btn ui-btn-sm" aria-label={`${text('重试','Retry')} · ${item.label}`} onClick={()=>{ if (item.key === 'datasets') void refreshDatasets(); else void item.query.refetch(); }}>{t('common.retry')}</button></div>)}
    {activeJob && step !== 'overview' && <Link to={`/jobs/${activeJob.id}`} className="version-run-status"><JobStatus status={activeJob.status}/><strong>{activeJob.name}</strong>{activeJob.progress?.total_steps ? <><ProgressBar className="version-run-progress" label={text('训练进度','Training progress')} value={activeJob.progress.step ?? 0} max={activeJob.progress.total_steps}/><span className="tabular-nums">{activeJob.progress.step ?? 0} / {activeJob.progress.total_steps}</span></> : null}<span className="run-status-action">{text('查看训练监控','View training monitor')}<ArrowRight size={14}/></span></Link>}
    {scopedReady && !unavailable && <>
      {step === 'results' ? <VersionResults projectId={id} versionId={versionId} readOnly={archived}/> : configQuery.isPending || datasetsQuery.isPending ? <div className="workspace-loading" role="status"><Loader2 size={16} className="animate-spin"/>{text('正在读取版本数据…','Loading version data…')}</div> : configQuery.isError || !config || (datasetsQuery.isError && !datasetsQuery.data) ? null : step === 'overview' ? <ProjectOverview project={project} version={versions.current} versionId={versionId} config={config} datasets={datasets}/> : <section className="version-data-section">

        {versionId ? <DatasetPipelinePanel projectId={id} versionId={versionId} config={config} readOnly={archived} datasets={datasets} onChanged={imported}
          datasetList={<ProjectDatasetCards datasets={datasets} projectId={id} versionId={versionId} onRefresh={() => refreshDatasets(true)} refreshing={datasetsQuery.isFetching}/>}
          importPanel={<ProjectDataImport key={`${id}/${versionId}`} projectId={id} versionId={versionId} onImported={imported} captionFormats={captionFormats}/>}/>
          : <div className={archived ? '' : 'version-data-layout'}><ProjectDatasetCards datasets={datasets} projectId={id} versionId={versionId} onRefresh={() => refreshDatasets(true)} refreshing={datasetsQuery.isFetching}/>{!archived && <ProjectDataImport key={`${id}/${versionId}`} projectId={id} versionId={versionId} onImported={imported} captionFormats={captionFormats}/>}</div>}
      </section>}
    </>}
  </div>;
}
